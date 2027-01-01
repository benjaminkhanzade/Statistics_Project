"""Phase 4: prespecified MoCA regressions and morphology geometry."""
import csv
import json
import os
from itertools import combinations
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy import linalg, optimize, sparse, stats
from scipy.spatial.distance import cdist
from reportlab import rl_config
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'phase4'
FIG = ROOT / 'figures' / 'phase4'
SEED = 42
BOOT = 2000
GRAPH_BOOT = 199
PERM = 9999
GROUPS = ('Normal', 'Impaired, not MCI', 'MCI', 'Dementia')
VOL, THICK, AGE, EDUC, SEX = ('Volume +100 mm³', 'Thickness +0.1 mm',
                            'Age +1 year', 'Education +1 year', 'Sex 2 vs 1')
PALETTE = tuple(map(colors.HexColor, ('#176580', '#bb551f', '#77883d', '#784c87')))
INK = colors.HexColor('#183343')
rl_config.invariant = 1


def read_participants(filename):
    with (ROOT / 'data' / filename).open(newline='') as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = row['NACCID']
            if not key or key in rows:
                raise ValueError(f'Blank or duplicate participant key in {filename}')
            rows[key] = row
    return rows


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def load_records():
    uds = read_participants('udslong_imputed.csv')
    mri = read_participants('mriscanclean.csv')
    with (ROOT / 'data' / 'combined_adjacency_matrix.csv').open(newline='') as stream:
        header, *rows = list(csv.reader(stream))
    regions = header[1:]
    row_map = {row[0]: row[1:] for row in rows}
    adjacency = np.array([row_map[region] for region in regions], dtype=int)
    if (len(regions) != 62 or len(set(regions)) != 62 or len(rows) != 62
            or set(row_map) != set(regions) or not np.array_equal(adjacency, adjacency.T)
            or not np.isin(adjacency, (0, 1)).all()):
        raise ValueError('Unexpected anatomical adjacency')
    loops = int(np.trace(adjacency))
    np.fill_diagonal(adjacency, 0)
    fields = []
    for region in regions:
        hemi, name = region.split('_', 1)
        fields.append({'left': 'LH', 'right': 'RH'}[hemi] + '_' + name.replace('_', '').upper())
    volumes, thicknesses, clinical, ids = [], [], [], []
    linked = sorted(uds.keys() & mri.keys())
    for key in linked:
        row, scan = uds[key], mri[key]
        group = number(row['NACCUDSD'])
        if group != number(scan['NACCUDSD']) or group not in (1, 2, 3, 4):
            raise ValueError('Invalid or inconsistent cognitive status')
        age = number(row['NACCAGE'])
        if not np.isfinite(age) or age < 65:
            continue
        ids.append(key)
        clinical.append([number(row[name]) for name in ('MOCATOTS', 'NACCAGE', 'EDUC', 'SEX', 'NACCUDSD')])
        volumes.append([number(scan[field + '_GVOL']) for field in fields])
        thicknesses.append([number(scan[field + '_AVGTH']) for field in fields])
    response, age, educ, sex, group = np.array(clinical).T
    volumes, thicknesses = np.array(volumes), np.array(thicknesses)
    ent = [fields.index(hemi + '_ENTORHINAL') for hemi in ('LH', 'RH')]

    def positive(matrix):
        return np.all(np.isfinite(matrix) & (matrix > 0), axis=1)

    masks = {'invalid MoCA': ~((response >= 0) & (response <= 30)),
             'invalid education': ~(np.isfinite(educ) & (educ >= 0) & (educ != 99)),
             'invalid sex': ~np.isin(sex, (1, 2)),
             'invalid entorhinal volume': ~positive(volumes[:, ent]),
             'invalid entorhinal thickness': ~positive(thicknesses[:, ent])}
    regression = ~np.logical_or.reduce(list(masks.values()))
    geometric = regression & positive(volumes) & positive(thicknesses)
    audit = dict(uds=len(uds), mri=len(mri), linked=len(linked), eligible=len(ids),
                 regression=int(regression.sum()), geometric=int(geometric.sum()),
                 exclusions={key: int(mask.sum()) for key, mask in masks.items()},
                 geometry_additional_exclusions=int((regression & ~geometric).sum()),
                 anatomical_self_loops_removed=loops, regions=regions)
    predictors = {VOL: (volumes[:, ent].mean(axis=1) - 1500) / 100,
                  THICK: (thicknesses[:, ent].mean(axis=1) - 3) / .1,
                  AGE: age - 75, EDUC: educ - 16, SEX: (sex == 2).astype(float)}
    return (audit, np.array(ids), response, predictors, volumes, thicknesses,
            group.astype(int) - 1, regression, geometric, adjacency)


def interval(draws):
    return np.quantile(draws, [.025, .975], axis=0).T.tolist()


def ols(matrix, response, inference=True):
    beta, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError('Rank deficient regression design')
    fit = matrix @ beta
    residual = response - fit
    sse = residual @ residual
    nobs, npar = matrix.shape
    df = nobs - npar
    mse = sse / df
    r2 = 1 - sse / np.sum((response - response.mean()) ** 2)
    if not inference:
        return np.r_[beta, r2, np.sqrt(mse)]
    inverse = linalg.inv(matrix.T @ matrix)
    leverage = np.einsum('ij,jk,ik->i', matrix, inverse, matrix)
    se = np.sqrt(np.diag(inverse) * mse)
    robust_se = np.linalg.norm((inverse @ matrix.T) * (residual / (1 - leverage)), axis=1)
    critical = stats.t.ppf(.975, df)
    deleted = (sse - residual ** 2 / (1 - leverage)) / (df - 1)
    student = residual / np.sqrt(deleted * (1 - leverage))
    cook = (residual ** 2 / (npar * mse)) * leverage / (1 - leverage) ** 2
    dffits = student * np.sqrt(leverage / (1 - leverage))
    return dict(beta=beta, se=se, ci=np.column_stack((beta-critical*se, beta+critical*se)),
                hc3_ci=np.column_stack((beta-critical*robust_se, beta+critical*robust_se)),
                t=beta/se, p=2*stats.t.sf(abs(beta/se), df), fit=fit, residual=residual,
                sse=sse, r2=r2, rse=np.sqrt(mse), df=df, n=nobs, inverse=inverse,
                leverage=leverage, student=student, cook=cook, dffits=dffits)


def corr(first, second):
    return np.corrcoef(first, second)[0, 1]


def regression_analysis(ids, response, predictors, mask, rng):
    response = response[mask]
    specs = {'Simple volume': (VOL,), 'Simple thickness': (THICK,),
             'UDS only': (AGE, EDUC, SEX), 'MRI only': (VOL, THICK),
             'UDS + MRI': (VOL, THICK, AGE, EDUC, SEX),
             'Volume + age + education': (VOL, AGE, EDUC),
             'Thickness + age + education': (THICK, AGE, EDUC)}
    matrices = {key: np.column_stack([np.ones(mask.sum()), *[predictors[term][mask] for term in terms]])
                for key, terms in specs.items()}
    draws = rng.integers(len(response), size=(BOOT, len(response)))
    models, fits, bootstrap_fit = {}, {}, {}
    for key, matrix in matrices.items():
        fit = fits[key] = ols(matrix, response)
        resampled = np.array([ols(matrix[index], response[index], False) for index in draws])
        bootstrap_fit[key] = resampled[:, -2:]
        models[key] = {name: fit[name] for name in ('n', 'df', 'sse', 'r2', 'rse')}
        models[key].update(r2_ci=interval(resampled[:, -2]), rse_ci=interval(resampled[:, -1]),
                           coefficients=[dict(term=term, estimate=fit['beta'][i], se=fit['se'][i],
                                              ci=fit['ci'][i], hc3_ci=fit['hc3_ci'][i],
                                              bootstrap_ci=interval(resampled[:, i]),
                                              t=fit['t'][i], p=fit['p'][i])
                                         for i, term in enumerate(('Intercept', *specs[key]))])
    main = fits['UDS + MRI']
    matrix = matrices['UDS + MRI']
    nobs, npar = matrix.shape
    thresholds = dict(cook=4/nobs, leverage=2*npar/nobs, dffits=2*np.sqrt(npar/nobs), student=3.)
    diagnostics = {name: {'threshold': threshold, 'count': int((abs(main[name]) > threshold).sum()),
                          'max_abs': float(abs(main[name]).max())}
                   for name, threshold in thresholds.items()}
    flagged = np.logical_or.reduce([abs(main[key]) > value for key, value in thresholds.items()])
    audit_rows = []
    for i in np.flatnonzero(flagged):
        delta = -(main['inverse'] @ matrix[i]) * main['residual'][i] / (1-main['leverage'][i])
        audit_rows.append(dict(naccid=ids[mask][i], fitted=main['fit'][i], residual=main['residual'][i],
                               delta_volume=delta[1], delta_thickness=delta[2],
                               **{key: main[key][i] for key in thresholds}))
    audit_rows.sort(key=lambda row: -row['cook'])
    order = np.argsort(main['fit'])
    bins = [dict(fitted=float(main['fit'][part].mean()),
                 residual=float(main['residual'][part].mean()),
                 sd=float(main['residual'][part].std(ddof=1))) for part in np.array_split(order, 6)]
    simple = fits['Simple volume']
    mean = simple['beta'][0]
    se_mean = simple['rse'] * np.sqrt(simple['inverse'][0, 0])
    critical = stats.t.ppf(.975, simple['df'])
    prediction = dict(volume_mm3=1500, mean=mean,
                      mean_ci=mean+critical*se_mean*np.array([-1, 1]),
                      prediction_interval=mean+critical*np.hypot(se_mean, simple['rse'])*np.array([-1, 1]))
    volume = matrices['Simple volume'][:, 1]
    pearson, spearman = stats.pearsonr(volume, response), stats.spearmanr(volume, response)
    correlations = dict(pearson=pearson.statistic, pearson_p=pearson.pvalue,
                        pearson_ci=interval([corr(volume[i], response[i]) for i in draws]),
                        spearman=spearman.statistic, spearman_p=spearman.pvalue,
                        spearman_ci=interval([stats.spearmanr(volume[i], response[i]).statistic for i in draws]))
    correlation_matrix = np.corrcoef(matrix[:, 1:].T)
    vif = np.diag(linalg.inv(correlation_matrix))
    adjusted = fits['Volume + age + education']['beta']
    covariate_slope = np.array([ols(matrices['Simple volume'], matrix[:, j], False)[1] for j in (3, 4)])
    correction = residual_correction(response, matrix, main, order, bins, draws, fits)
    comparisons = []
    for base, expanded in [('Simple volume', 'Volume + age + education'),
                           ('UDS only', 'UDS + MRI'), ('MRI only', 'UDS + MRI')]:
        comparisons.append(dict(base=base, expanded=expanded,
                                delta_r2=fits[expanded]['r2']-fits[base]['r2'],
                                delta_rse=fits[expanded]['rse']-fits[base]['rse'],
                                ci=interval(bootstrap_fit[expanded]-bootstrap_fit[base])))
    return dict(models=models, diagnostics=diagnostics, influence=audit_rows, residual_bins=bins,
                boundary_predictions=int(((main['fit'] < 0) | (main['fit'] > 30)).sum()),
                correction=correction, prediction=prediction, correlations=correlations, comparisons=comparisons,
                vif=dict(zip(specs['UDS + MRI'], vif)), correlation_matrix=correlation_matrix,
                omitted_variable=dict(covariate_slopes=covariate_slope,
                                      contributions=covariate_slope*adjusted[2:],
                                      observed_change=simple['beta'][1]-adjusted[1])), fits


def residual_correction(response, matrix, main, order, bins, draws, fits):
    spreads = [row['sd'] for row in bins]
    if max(spreads)/min(spreads) < 1.5 and max(abs(row['residual']) for row in bins) <= .2*main['rse']:
        return None

    def transform(values):
        return np.arcsin(np.sqrt((values + .375)/30.75))

    def back(values):
        return np.clip(30.75*np.sin(np.clip(values, 0, np.pi/2))**2-.375, 0, 30)

    def metrics(residual):
        parts = np.array_split(order, 6)
        sd = [residual[part].std(ddof=1) for part in parts]
        return [np.sqrt(np.mean(residual**2)), max(sd)/min(sd),
                max(abs(residual[part].mean()) for part in parts)]

    transformed = ols(matrix, transform(response))
    restored = back(transformed['fit'])
    fits['Transformed'] = transformed
    fits['Back-transformed'] = {'fit': restored, 'residual': response-restored}
    pairs = []
    npar = matrix.shape[1]
    for index in draws:
        subset, observed = matrix[index], response[index]
        raw = subset @ ols(subset, observed, False)[:npar]
        inverse = back(subset @ ols(subset, transform(observed), False)[:npar])
        pairs.append(np.sqrt(np.mean((observed-inverse)**2))-np.sqrt(np.mean((observed-raw)**2)))
    return dict(original=metrics(main['residual']), back_transformed=metrics(response-restored),
                rmse_difference_ci=interval(pairs), transformed_r2=transformed['r2'],
                transformed_rse=transformed['rse'], transformed_beta=transformed['beta'],
                transformed_hc3_ci=transformed['hc3_ci'])


def whiten(features):
    scale = features.std(axis=0, ddof=1)
    centered = features - features.mean(axis=0)
    standardized = centered / scale
    covariance = standardized.T @ standardized / (len(features)-1)
    eigenvalues, axes = linalg.eigh(.95*covariance+.05*np.eye(features.shape[1]))
    whitening = (axes * eigenvalues**-.5) @ axes.T
    jacobian = whitening / scale
    return standardized, standardized @ whitening, eigenvalues[-1]/eigenvalues[0], np.linalg.cond(jacobian)**2


def metric_analysis(views, group, response, rng):
    cutpoints = np.quantile(response, [1/3, 2/3])
    tertiles = np.digitize(response, cutpoints, right=True)
    result = dict(tertile_cutpoints=cutpoints, views={})
    coords = {}
    for name, features in views.items():
        standardized, white, condition, native = whiten(features)
        indices = rng.integers(len(features), size=(399, len(features)))
        conditions = np.array([whiten(features[index])[2:] for index in indices])
        coords[name] = (standardized, white)
        distances = {}
        for key, labels, names in [('status', group, GROUPS), ('MoCA', tertiles, ('Low', 'Middle', 'High'))]:
            arrays = [white[labels == i] for i in range(len(names))]
            sample_means = []
            for array in arrays:
                means = [array[rng.integers(len(array), size=(200, len(array)))].mean(axis=1)
                         for _ in range(BOOT//200)]
                sample_means.append(np.concatenate(means))
            distances[key] = [
                centroid_distance(names, arrays, sample_means, i, j)
                for i, j in combinations(range(len(names)), 2)]
        result['views'][name] = dict(condition_standardized=condition, condition_input=native,
                                     condition_standardized_ci=interval(conditions[:, 0]),
                                     condition_input_ci=interval(conditions[:, 1]), distances=distances)
    return result, coords


def centroid_distance(names, arrays, sample_means, first, second):
    difference = arrays[first].mean(axis=0)-arrays[second].mean(axis=0)
    distance = np.linalg.norm(difference)
    radius = np.quantile(np.linalg.norm(sample_means[first]-sample_means[second]-difference, axis=1), .95)
    return dict(pair=f'{names[first]} / {names[second]}', counts=[len(arrays[first]), len(arrays[second])],
                distance=distance, ci=[max(0., distance-radius), distance+radius])


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError('Cannot normalize a zero vector')
    return vectors / lengths


def age_geodesic(time, direction):
    def profile(speed, vectors=False):
        phase = np.column_stack((np.cos(speed*time), np.sin(speed*time)))
        left, values, right = linalg.svd(direction.T @ phase, full_matrices=False)
        return (left @ right).T if vectors else -values.sum()

    grid = np.linspace(0, np.pi / np.ptp(time), 25)
    values = [profile(speed) for speed in grid]
    best = int(np.argmin(values))
    local = optimize.minimize_scalar(profile, bounds=(grid[max(0, best-1)], grid[min(best+1, 24)]),
                                     method='bounded')
    speed = min((grid[best], local.x), key=profile)
    point, tangent = profile(speed, True)
    return point, speed*tangent, speed


def geodesic_analysis(time, direction, y, volume, rng):
    def fit(t, vectors):
        point, velocity, speed = age_geodesic(t, vectors)
        predicted = np.cos(speed*t[:, None])*point
        if speed > 0:
            predicted += np.sin(speed*t[:, None])*velocity/speed
        design = np.column_stack((np.ones(len(t)), t))
        affine = design @ linalg.lstsq(design, vectors)[0]
        angular = lambda fitted: np.arccos(np.clip(np.sum(vectors*fitted, axis=1), -1, 1))
        sphere_sse = np.sum(angular(predicted)**2)
        affine_sse = np.sum(angular(unit(affine))**2)
        return point, velocity, speed, sphere_sse, affine_sse, np.sum((vectors-affine)**2)

    point, velocity, speed, sse, baseline, chord = fit(time, direction)
    if speed == 0:
        raise ValueError('Geodesic direction is unidentified')
    tangent = velocity/speed
    phase = np.arctan2(direction @ tangent, direction @ point)
    pairs = []
    for _ in range(399):
        index = rng.integers(len(time), size=len(time))
        initial, initial_velocity, rate, geod, affine, _ = fit(time[index], direction[index])
        pairs.append(np.r_[initial, initial_velocity, rate, geod-affine,
                           np.arccos(np.clip(initial @ point, -1, 1)),
                           corr(phase[index], y[index]), corr(phase[index], volume[index])])
    pairs = np.array(pairs)
    dimensions = len(point)
    results = dict(initial_point=point, initial_velocity=velocity, speed=speed,
                   initial_point_ci=interval(pairs[:, :dimensions]),
                   initial_velocity_ci=interval(pairs[:, dimensions:2*dimensions]),
                   speed_ci=interval(pairs[:, -5]), angular_sse=sse,
                   affine_angular_sse=baseline, affine_chord_sse=chord,
                   angular_sse_difference_ci=interval(pairs[:, -4]),
                   initial_point_95pct_radius=np.quantile(pairs[:, -3], .95),
                   phase_moca_r=corr(phase, y), phase_moca_ci=interval(pairs[:, -2]),
                   phase_volume_r=corr(phase, volume), phase_volume_ci=interval(pairs[:, -1]))
    return results, phase


def knn_graph(coords, k):
    distances = cdist(coords, coords, 'sqeuclidean')
    np.fill_diagonal(distances, np.inf)
    neighbor = np.argsort(distances, axis=1, kind='stable')[:, :k]
    nobs = len(coords)
    directed = sparse.csr_matrix((np.ones(nobs*k), (np.repeat(np.arange(nobs), k), neighbor.ravel())),
                                 shape=(nobs, nobs))
    return directed.maximum(directed.T)


def graph_geometry(adjacency, modes=5):
    adjacency = sparse.csr_matrix(adjacency, dtype=float)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    safe = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    laplacian = sparse.diags((degree > 0).astype(float)) - sparse.diags(safe) @ adjacency @ sparse.diags(safe)
    if len(degree) <= 100:
        eigenvalues, vectors = linalg.eigh(laplacian.toarray())
        heat = (vectors ** 2) @ np.exp(-eigenvalues)
    else:
        start = np.random.default_rng(SEED).standard_normal(len(degree))
        eigenvalues, vectors = sparse.linalg.eigsh(laplacian, k=modes, which='SA', v0=start, tol=1e-8)
        heat = None
    order = np.argsort(eigenvalues)
    eigenvalues, vectors = np.maximum(eigenvalues[order], 0), vectors[:, order]
    row, col = sparse.triu(adjacency, k=1).nonzero()
    edge = 4 - degree[row] - degree[col]
    sums = np.bincount(np.r_[row, col], weights=np.tile(edge, 2), minlength=len(degree))
    curvature = np.divide(sums, degree, out=np.zeros_like(degree), where=degree > 0)
    return eigenvalues, vectors, curvature, heat, edge, degree, laplacian


def graph_analysis(coords, group, response, volume, thickness, anatomical, rng):
    settings = [('Whitened log volume', coords['Log volume'][1], 12),
                ('Whitened log volume', coords['Log volume'][1], 8),
                ('Whitened log volume', coords['Log volume'][1], 20),
                ('Standardized log volume', coords['Log volume'][0], 12),
                ('Whitened thickness', coords['Thickness'][1], 12)]
    results = []
    for name, data, k in settings:
        graph = knn_graph(data, k)
        eig, vec, curvature, _, edge, degree, lap = graph_geometry(graph)
        components = sparse.csgraph.connected_components(graph, return_labels=False)
        if components != 1:
            raise ValueError('Disconnected participant graph')
        embedding = vec[:, 1:3]/np.sqrt(degree[:, None])
        for index in range(2):
            if corr(embedding[:, index], volume) < 0:
                embedding[:, index] *= -1
        groups = [curvature[group == index] for index in range(len(GROUPS))]
        summary = [dict(n=len(values), mean=values.mean(), quartiles=np.quantile(values, [.25, .5, .75]))
                   for values in groups]
        rank = stats.rankdata(curvature)
        counts = np.bincount(group)
        factor = 12 / (len(group)*(len(group)+1)*stats.tiecorrect(rank))

        def statistic(labels):
            return factor*np.sum(np.bincount(labels, weights=rank)**2/counts)-3*(len(group)+1)/stats.tiecorrect(rank)

        observed = statistic(group)
        pvalue = (1 + sum(statistic(rng.permutation(group)) >= observed-1e-10
                          for _ in range(PERM))) / (1+PERM)
        targets = (response, volume, thickness)
        correlations = np.array([[corr(mode, target) for target in targets] for mode in embedding.T])
        pc = linalg.svd(data - data.mean(axis=0), full_matrices=False)[0][:, 0]
        if corr(pc, volume) < 0:
            pc *= -1
        item = dict(metric=name, k=k, edges=len(edge), components=components, group_curvature=summary,
                    kruskal_h=observed, permutation_p=pvalue, eigenvalues=eig, two_mode_gap=eig[3]-eig[2],
                    mode_correlations=correlations, pc1_correlations=[corr(pc, target) for target in targets],
                    pc1_mode_correlations=[corr(pc, mode) for mode in embedding.T],
                    global_edge_curvature_quantiles=np.quantile(edge, [0, .25, .5, .75, 1]))
        if not results:
            primary_embedding, primary_curvature = embedding, curvature
            thermo = sparse.linalg.expm_multiply(-lap, np.ones(len(group))/np.sqrt(len(group)))
            item['heat_uniform_energy_t1'] = thermo @ thermo
            item['heat_trace_t1_per_node'] = np.exp(-linalg.eigvalsh(lap.toarray())).mean()
            item['conditional_group_curvature_ci'] = [
                interval(values[rng.integers(len(values), size=(BOOT, len(values)))].mean(axis=1))
                for values in groups]
            boot = []
            for _ in range(GRAPH_BOOT):
                index = np.sort(np.concatenate([rng.choice(np.flatnonzero(group == j),
                                size=max(2, round(count*.8)), replace=False) for j, count in enumerate(counts)]))
                new_graph = knn_graph(data[index], k)
                eig_b, vec_b, curv_b, _, _, degree_b, _ = graph_geometry(new_graph)
                if sparse.csgraph.connected_components(new_graph, return_labels=False) != 1:
                    continue
                new_embedding = vec_b[:, 1:3] / np.sqrt(degree_b[:, None])
                similarity = np.array([[corr(embedding[index, i], new_embedding[:, j])
                                        for j in range(2)] for i in range(2)])
                if abs(similarity[0, 1])+abs(similarity[1, 0]) > abs(similarity[0, 0])+abs(similarity[1, 1]):
                    new_embedding = new_embedding[:, ::-1]
                    similarity = similarity[:, ::-1]
                new_embedding *= np.sign(np.diag(similarity))
                boot.append([eig_b[3]-eig_b[2],
                             *[curv_b[group[index] == j].mean() for j in range(len(GROUPS))],
                             *[corr(mode, target[index]) for mode in new_embedding.T for target in targets]])
            ranges = interval(boot)
            item.update(subsample_replicates=len(boot), subsample_gap_range=ranges[0],
                        subsample_group_curvature_ranges=ranges[1:5],
                        subsample_mode_correlation_ranges=np.array(ranges[5:]).reshape(2, 3, 2))
        results.append(item)
    aeig, _, acurv, heat, aedge, degree, _ = graph_geometry(anatomical)
    anatomy = dict(components=sparse.csgraph.connected_components(sparse.csr_matrix(anatomical), return_labels=False),
                   isolates=int((degree == 0).sum()), edges=len(aedge), eigenvalues=aeig,
                   node_curvature=acurv, heat_diagonal_t1=heat, heat_trace_t1_per_node=heat.mean(),
                   edge_curvature_quantiles=np.quantile(aedge, [0, .25, .5, .75, 1]))
    return dict(participant=results, anatomical=anatomy), primary_embedding, primary_curvature


def chart(filename, title, xlabel, ylabel, series, lines=(), bars=(), xlabels=()):
    drawing = Drawing(495, 260)
    drawing.add(Rect(0, 0, 500, 260, fillColor=colors.white, strokeColor=None))
    drawing.add(String(250, 241, title, textAnchor='middle', fontSize=14, fillColor=INK))
    all_x = np.concatenate([item[0] for item in (*series, *lines)] +
                           [[bar[0], bar[1]] for bar in bars])
    all_y = np.concatenate([item[1] for item in (*series, *lines)] +
                           [[bar[2]] for bar in bars])
    xmin, xmax, ymin, ymax = all_x.min(), all_x.max(), all_y.min(), all_y.max()
    span_x, span_y = max(xmax-xmin, 1e-9), max(ymax-ymin, 1e-9)
    xmin, xmax, ymin, ymax = xmin-.05*span_x, xmax+.05*span_x, ymin-.10*span_y, ymax+.10*span_y
    left = 113 if xlabels else 64
    px = lambda value: left + (480-left)*(value-xmin)/(xmax-xmin)
    py = lambda value: 40 + 181*(value-ymin)/(ymax-ymin)
    for value in np.linspace(xmin, xmax, 6):
        drawing.add(Line(px(value), 40, px(value), 221, strokeColor=colors.HexColor('#e2e8ea')))
        drawing.add(String(px(value), 28, f'{value:.3g}', textAnchor='middle', fontSize=8))
    for value, label in xlabels or [(value, f'{value:.3g}') for value in np.linspace(ymin, ymax, 5)]:
        drawing.add(Line(left, py(value), 480, py(value), strokeColor=colors.HexColor('#e2e8ea')))
        drawing.add(String(left-6, py(value)-3, label, textAnchor='end', fontSize=8))
    drawing.add(String(275, 10, xlabel, textAnchor='middle', fontSize=9))
    if ylabel:
        from reportlab.graphics.shapes import Group
        axis = Group(String(0, 0, ylabel, textAnchor='middle', fontSize=9))
        axis.rotate(90)
        axis.translate(13, 129)
        drawing.add(axis)
    for xvals, yvals, color in series:
        for xval, yval in zip(xvals, yvals):
            drawing.add(Circle(px(xval), py(yval), 1.5, fillColor=color, strokeColor=None, fillOpacity=.48))
    for xvals, yvals, color in lines:
        for xa, ya, xb, yb in zip(xvals[:-1], yvals[:-1], xvals[1:], yvals[1:]):
            drawing.add(Line(px(xa), py(ya), px(xb), py(yb), strokeColor=color, strokeWidth=1.7))
    for lo, hi, row, estimate, color in bars:
        drawing.add(Line(px(lo), py(row), px(hi), py(row), strokeColor=color, strokeWidth=1.6))
        drawing.add(Circle(px(estimate), py(row), 3, fillColor=color, strokeColor=None))
    renderSVG.drawToFile(drawing, str(FIG / f'{filename}.svg'))
    renderPDF.drawToFile(drawing, str(FIG / f'{filename}.pdf'))
    return drawing


def make_figures(y, volume, time, phase, group, fits, regression, geometry, embedding, curvature):
    figures = {}
    simple, main = fits['Simple volume'], fits['UDS + MRI']
    grid = np.sort(volume)
    figures['scatter'] = chart('scatter', 'MoCA and bilateral entorhinal volume', 'Volume (mm³)', 'MoCA (points)',
                               [(volume, y, PALETTE[0])],
                               [(grid, simple['beta'][0]+simple['beta'][1]*(grid-1500)/100, PALETTE[1])])
    bins = regression['residual_bins']
    figures['residuals'] = chart('residuals', 'Combined model: residuals vs fitted', 'Fitted MoCA', 'Residual (points)',
                                 [(main['fit'], main['residual'], PALETTE[0])],
                                 [([main['fit'].min(), main['fit'].max()], [0, 0], INK),
                                  ([row['fitted'] for row in bins], [row['residual'] for row in bins], PALETTE[1])])
    theoretical, observed = stats.probplot(main['student'], fit=False)
    figures['qq'] = chart('qq', 'Normal Q–Q: deleted studentized residuals', 'Theoretical normal quantile',
                          'Observed quantile', [(theoretical, observed, PALETTE[0])],
                          [([-3, 3], [-3, 3], PALETTE[1])])
    figures['influence'] = chart('influence', 'Combined model: leverage and influence', 'Leverage', "Cook’s D",
                                 [(main['leverage'], main['cook'], PALETTE[0])])
    if regression['correction']:
        alternative = fits['Back-transformed']
        figures['transformation'] = chart('transformation', 'Back-transformed fit: residuals', 'Fitted MoCA',
                                          'Residual (points)', [(alternative['fit'], alternative['residual'], PALETTE[0])],
                                          [([alternative['fit'].min(), alternative['fit'].max()], [0, 0], INK)])
    keys = ['Simple volume', 'Volume + age + education', 'MRI only', 'UDS + MRI']
    bars = []
    for i, key in enumerate(keys):
        coefficient = regression['models'][key]['coefficients'][1]
        bars.append((*coefficient['hc3_ci'], i, coefficient['estimate'], PALETTE[0]))
    figures['coefficients'] = chart('coefficients', 'Volume slope by model', 'MoCA points per +100 mm³', None,
                                    [], bars=bars, xlabels=list(enumerate(keys)))
    groups = [(group == i, PALETTE[i]) for i in range(len(GROUPS))]
    ordered = np.sort(time)
    figures['geodesic'] = chart('geodesic', 'Age geodesic in its fitted plane', 'Age (years)', 'Projected phase (radians)',
                                [(time[mask]+75, phase[mask], color) for mask, color in groups],
                                [(ordered+75, ordered*geometry['geodesic']['speed'], INK)])
    groups_plot = []
    for i, (mask, color) in enumerate(groups):
        values = np.sort(curvature[mask])
        groups_plot.append((values, i+np.linspace(-.24, .24, len(values)), color))
    figures['curvature'] = chart('curvature', 'Participant Forman curvature by cognitive status',
                                 'Mean incident-edge curvature', None, groups_plot,
                                 xlabels=list(enumerate(GROUPS)))
    figures['spectral'] = chart('spectral', 'Participant graph: first two nonconstant modes', 'Mode 1', 'Mode 2',
                                [(embedding[mask, 0], embedding[mask, 1], color) for mask, color in groups])
    views = geometry['metric']['views']
    bars = [(*views[name]['condition_standardized_ci'], i, views[name]['condition_standardized'], PALETTE[i])
            for i, name in enumerate(views)]
    figures['condition'] = chart('condition', 'Condition of pullback metric', 'Condition number', None, [],
                                 bars=bars, xlabels=list(enumerate(views)))
    return figures


def format_ci(values):
    return f'[{values[0]:.3f}, {values[1]:.3f}]'


def build_report(result, figures):
    styles = getSampleStyleSheet()
    styles['BodyText'].fontSize = 10
    styles['BodyText'].leading = 14
    story = []
    audit, reg, geo = (result[name] for name in ('audit', 'regression', 'geometry'))
    models = reg['models']

    def p(value, style='BodyText'):
        story.append(Paragraph(value, styles[style]))

    def heading(value):
        p(value, 'Heading2')

    def table(caption, headers, data, widths=None, size=8):
        p(caption, 'Heading4')
        body = Table([headers, *data], colWidths=widths, repeatRows=1, hAlign='LEFT')
        body.setStyle(TableStyle([
            ('LINEABOVE', (0, 0), (-1, 0), 1, INK), ('LINEBELOW', (0, 0), (-1, 0), .5, INK),
            ('LINEBELOW', (0, -1), (-1, -1), 1, INK), ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), size), ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
        story.extend((body, Spacer(1, 6)))

    def fig(key, caption):
        drawing = figures[key]
        story.append(drawing)
        p(caption, 'Italic')

    simple = models['Simple volume']
    vb = simple['coefficients'][1]
    adjusted = models['Volume + age + education']['coefficients'][1]
    thick = models['Thickness + age + education']['coefficients'][1]
    sex = models['UDS + MRI']['coefficients'][-1]
    p('Phase 4 | MoCA and entorhinal MRI', 'Title')
    p(f'NACC UDS + MRI subset • {audit["regression"]} participants in regression • {audit["geometric"]} in geometry')
    heading('1. Response and predictors')
    p('MoCA (MOCATOTS) ranges from 0 to 30; higher scores indicate better cognitive performance. '
      'It is bounded, has ties and ceiling effects, and differences in score need not represent equal clinical differences. '
      'The question is whether MoCA is associated with entorhinal morphology among linked participants aged 65 or older. '
      'Use bilateral mean volume (mm³) and thickness (mm) because they capture complementary structural dimensions in '
      'the region named in the project card. Age accounts for age-related differences in brain structure and performance; '
      'education accounts for differences in test performance. The modality comparison adjusts for recorded sex as a '
      'demographic covariate related to morphology and possible differences in cognitive scores.')
    heading('2. Simple linear regression')
    p(f'At 1,500 mm³ the predicted mean is {simple["coefficients"][0]["estimate"]:.2f} MoCA points; '
      f'100 mm³ greater volume corresponds to a fitted mean change of {vb["estimate"]:+.3f} points. '
      f'The classical 95% slope CI is {format_ci(vb["ci"])}; t({simple["df"]}) = {vb["t"]:.2f}, '
      f'two-sided p = {vb["p"]:.3g} for a zero slope. The HC3 interval is {format_ci(vb["hc3_ci"])}.')
    fig('scatter', 'Figure 1. Each mark is one participant. Orange is the simple OLS fit.')
    heading('3. Multiple regression')
    p(f'The project-card models adjust for age and education separately for each MRI measure. Adjusted volume slope '
      f'{adjusted["estimate"]:.3f} points per 100 mm³ (HC3 {format_ci(adjusted["hc3_ci"])}); '
      f'adjusted thickness slope {thick["estimate"]:.3f} points per 0.1 mm (HC3 {format_ci(thick["hc3_ci"])}). '
      'Predictors were specified by the question. Cognitive status, function scores and other cognitive tests are '
      'excluded from regression because they overlap with the response or represent related clinical outcomes.')
    heading('4. Simple versus multiple regression')
    contributions = reg['omitted_variable']['contributions']
    p(f'The volume slope changes from {vb["estimate"]:.3f} to {adjusted["estimate"]:.3f} when adjusting for age and '
      f'education. The unadjusted-minus-adjusted difference decomposes exactly into {contributions[0]:+.3f} '
      f'from age and {contributions[1]:+.3f} from education: each term is its adjusted coefficient times its '
      'slope on volume. This describes measured confounding on the fitted scale; it cannot identify a causal effect. '
      'Table 1 compares explained variation and residual error.')
    fig('coefficients', 'Figure 2. Volume slopes and 95% HC3 intervals across four prespecified designs.')
    heading('5. Indicator coding')
    p(f'Recorded male (code 1) is the reference; recorded female (code 2) enters as an indicator. In the combined '
      f'model the conditional female minus male mean difference is {sex["estimate"]:+.3f} MoCA points '
      f'(HC3 {format_ci(sex["hc3_ci"])}), '
      'at equal MRI measures, age and education.')
    heading('6. Modality comparison by design')
    p('UDS only asks what demographics capture; MRI only isolates the association with morphology; UDS + MRI '
      'asks what the measures retain jointly. All models use the same rows. Fit is in-sample; it does not rank '
      'models for prediction. Intercepts use 1,500 mm³, 3 mm, age 75, education 16 and sex code 1 where applicable.')
    table('Table 1. Model fit and 95% percentile intervals', ['Model', 'R² [interval]', 'Residual SE, points [interval]'],
          [[name, f'{row["r2"]:.3f} {format_ci(row["r2_ci"])}', f'{row["rse"]:.3f} {format_ci(row["rse_ci"])}']
           for name, row in models.items()])
    table('Table 1b. Change when expanding a model (paired 95% bootstrap intervals)',
          ['Base model → expanded model', 'Change in R²', 'Change in residual SE'],
          [[f'{row["base"]} → {row["expanded"]}', f'{row["delta_r2"]:+.3f} {format_ci(row["ci"][0])}',
            f'{row["delta_rse"]:+.3f} {format_ci(row["ci"][1])}'] for row in reg['comparisons']])
    for label, names in [('2a', ('UDS only', 'MRI only', 'UDS + MRI')), ('2b', tuple(name for name in models
                                                                           if name not in ('UDS only', 'MRI only', 'UDS + MRI')))]:
        table(f'Table {label}. OLS coefficients and 95% HC3 intervals', ['Model / term', 'Estimate', 'HC3 interval'],
              [[f'{name} / {co["term"]}', f'{co["estimate"]:.3f}', format_ci(co['hc3_ci'])]
               for name in names for co in models[name]['coefficients']])
    heading('7. Residual and influence diagnostics')
    bins = reg['residual_bins']
    ratio = max(row['sd'] for row in bins)/min(row['sd'] for row in bins)
    p(f'Six fitted-value bins give a largest/smallest residual SD ratio of {ratio:.2f}. The orange line in '
      f'Figure 3 shows binned mean residuals from {min(row["residual"] for row in bins):.2f} to '
      f'{max(row["residual"] for row in bins):.2f} points. The means do not show a steady bend, but the spread '
      f'falls from {bins[0]["sd"]:.2f} to {bins[-1]["sd"]:.2f} points across the fitted range. '
      'The Q–Q plot shows a longer lower tail than the normal reference; '
      f'{reg["boundary_predictions"]} combined fitted values fall outside 0–30. '
      'Thresholds in Table 3 flag cases for review. No participant was dropped for influence.')
    table('Table 3. Flag counts and extremes (combined model)', ['Measure', 'Threshold', 'Flagged', 'Max |value|'],
          [[name, f'{row["threshold"]:.4f}', row['count'], f'{row["max_abs"]:.4f}']
           for name, row in reg['diagnostics'].items()])
    p(f'The results JSON records all {len(reg["influence"])} individually flagged IDs and both exact leave-one-out '
      'slope changes. Table 4 shows the five largest Cook distances; deltas describe diagnostic refits only.')
    table('Table 4. Most influential cases by Cook distance', ['Audit rank', 'Cook D', 'Leverage', 'DFFITS', 'Δ vol.', 'Δ thick.'],
          [[rank, *[f'{row[key]:.4f}' for key in ('cook', 'leverage', 'dffits', 'delta_volume', 'delta_thickness')]]
           for rank, row in enumerate(reg['influence'][:5], 1)])
    fig('residuals', 'Figure 3. Residuals and six binned means; dark line is zero.')
    fig('qq', 'Figure 4. Observed deleted residual quantiles; orange gives the standard normal reference.')
    fig('influence', 'Figure 5. Leverage versus Cook distance.')
    heading('8. Residual correction')
    correction = reg['correction']
    if correction:
        p('The fitted-bin spread ratio exceeded 1.5 or the largest absolute binned mean exceeded 20% of residual SE. '
          'The ceiling and uneven variance motivate one sensitivity model: arcsin(sqrt((MoCA + 0.375)/30.75)). '
          'This expands the ends of the score scale; it does not assume 30 independent trials. The inverse of the '
          'fitted transformed score is clipped to the valid range and is not a bias-corrected mean.')
        table('Table 5. Same rows and same bins on the original score scale',
              ['Fit', 'RMSE', 'SD ratio', 'Max |bin mean|'],
              [[name, *[f'{value:.3f}' for value in correction[key]]] for name, key in
               [('Original OLS', 'original'), ('Back-transformed', 'back_transformed')]])
        delta = correction['back_transformed'][0]-correction['original'][0]
        p(f'The back-transformed RMSE change is {delta:+.3f} points (paired bootstrap '
          f'{format_ci(correction["rmse_difference_ci"])}). The original-scale spread ratio and mean residual '
          'pattern did not improve. Keep OLS for coefficient interpretation and treat '
          'the transformation as a sensitivity check.')
        fig('transformation', 'Figure 6. Residuals after back-transforming the sensitivity fit.')
    else:
        p('Neither the 1.5 spread-ratio screen nor the 20% binned residual-mean screen was triggered. No transform was tried.')
    heading('9. Mean and prediction intervals')
    pred = reg['prediction']
    p(f'At 1,500 mm³, close to the Phase 2 cohort median, the simple fitted mean is {pred["mean"]:.2f}. '
      f'The 95% CI for the mean is {format_ci(pred["mean_ci"])}. The 95% prediction interval for one new '
      f'comparable participant is {format_ci(pred["prediction_interval"])}. The latter adds individual variability '
      'to uncertainty in the mean. These are classical intervals; nonconstant residual spread and the bounded '
      'score make nominal coverage approximate, and mathematical limits may extend past the score scale.')
    heading('10. Correlation and regression')
    correlations = reg['correlations']
    p(f'For volume and MoCA, Pearson r = {correlations["pearson"]:.3f} '
      f'{format_ci(correlations["pearson_ci"])}; Spearman rho = {correlations["spearman"]:.3f} '
      f'{format_ci(correlations["spearman_ci"])}. Pearson measures linear association (r² equals simple R²); '
      'Spearman ranks both variables and measures monotonic association with ties. The OLS slope gives change '
      'in MoCA points per MRI unit. Correlation alone does not establish cause.')
    heading('11. Multicollinearity')
    table('Table 6. Combined model collinearity', ['Predictor', 'VIF', 'Tolerance'],
          [[term, f'{value:.3f}', f'{1/value:.3f}'] for term, value in reg['vif'].items()])
    maximum = max(reg['vif'].values())
    p(f'The largest VIF is {maximum:.2f}: its coefficient SE is multiplied by sqrt(VIF) = {np.sqrt(maximum):.2f} '
      'relative to the same predictor variation and error variance with orthogonal columns. Conditional MRI slopes '
      'can reflect only the variation unique to each measure. The full correlation matrix is in the results JSON.')
    heading('12. Visits, linkage and cohort audit')
    table('Table 7. Record counts and validity checks', ['Stage / rule', 'Count'],
          [[key, audit[key]] for key in ('uds', 'mri', 'linked', 'eligible', 'regression', 'geometric')]
          + list(audit['exclusions'].items()) + [['Additional geometry exclusions', audit['geometry_additional_exclusions']]])
    p('IDs are unique within each supplied file and cognitive status agrees across the linked records. We retain '
      'the single supplied row per participant. There are no visit IDs, UDS dates or scan dates; neither the baseline '
      'visit nor the amount of time between UDS and MRI can be verified. Invalid values are excluded by the '
      'ranges in the project card, with a common regression sample. Geometry requires positive, finite measurements '
      'for all regions in both views. Exclusion counts can overlap.')
    heading('Course rubric crosswalk | Phase 4')
    table('amarpr.pdf, pages 13–15: official Path C requirements',
          ['Official tasks', 'Report evidence'],
          [['Common 1 / 2–3 / 4 / 5 / 6', 'Sections 1 / 2 / 3 / 4 / 5'],
           ['Common 7–11', 'Sections 7–11'],
           ['NACC C1 / C2–C4 / C5 / C6', 'Sections 1 / 6 / 12 / 7'],
           ['Geometry extension', 'G1–G5; supplemental to the course rubric']])
    geometry_report(p, heading, table, fig, geo, simple)
    p(f'Reproducibility and assumptions. Run python src/phase4_analysis.py from the repository root. Seed {SEED}. '
      f'Use {BOOT:,} paired participant bootstrap draws for regression/correlation and within-group, fixed-map draws '
      'for centroid distances; 399 participant draws refit the metric condition and 399 refit the geodesic in fixed '
      'preprocessed coordinates. Intervals are marginal 95% unless identified as subsample ranges. OLS interpretation '
      'assumes an approximately linear conditional mean and independent participant records; classical inference '
      'also assumes constant variance and approximate normality where needed. HC3 and paired resampling address '
      'uneven variance, but center or scanner clustering could not be assessed. The imputation procedure and '
      'original missingness mask are unknown. No intracranial-size normalization or harmonization is possible from '
      'these extracts. Cognitive status is not etiologic diagnosis; the subset is not a population probability '
      'sample. Geometry is exploratory, cross-sectional and associational.')
    p('Course reference: Wonnacott &amp; Wonnacott, <i>Introductory Statistics</i>, 5th ed., '
      'chapters on correlation and regression. Graph reference: Forman (2003), <i>Bochner’s Method for Cell Complexes '
      'and Combinatorial Ricci Curvature</i>. Spectral reference: Coifman and Lafon (2006), <i>Diffusion Maps</i>.')
    checklist = [('1', 'load_records / regression_analysis', '§1'),
                 ('2', 'ols / regression_analysis / make_figures', '§2, Fig. 1'),
                 ('3', 'regression_analysis', '§3, Table 2b'),
                 ('4', 'regression_analysis / make_figures', '§4, Table 1, Fig. 2'),
                 ('5', 'load_records / regression_analysis', '§5, Table 2a'),
                 ('6', 'regression_analysis', '§6, Tables 1–2'),
                 ('7', 'ols / regression_analysis / make_figures', '§7, Tables 3–4, Figs. 3–5'),
                 ('8', 'residual_correction', '§8'),
                 ('9', 'regression_analysis', '§9'),
                 ('10', 'regression_analysis', '§10'),
                 ('11', 'regression_analysis', '§11, Table 6'),
                 ('12', 'load_records', '§12, Table 7'),
                 ('G1', 'whiten / metric_analysis', 'G1, Table 8, Fig. 7'),
                 ('G2', 'age_geodesic / geodesic_analysis', 'G2, Table 9, Fig. 8'),
                 ('G3', 'graph_geometry / graph_analysis', 'G3, Table 10, Fig. 9'),
                 ('G4', 'graph_geometry / graph_analysis', 'G4, Table 11, Fig. 10'),
                 ('G5', 'metric_analysis / graph_analysis', 'G5, Table 12')]
    table('Self-check. Implementation in src/phase4_analysis.py', ['Requirement', 'Function', 'Evidence'], checklist)

    def footer(canvas, doc):
        canvas.setFillColor(INK)
        canvas.setFont('Helvetica', 8)
        canvas.drawString(52, 29, 'NACC • Phase 4 / Statistics Project')
        canvas.drawRightString(543, 29, str(doc.page))

    SimpleDocTemplate(str(ROOT / 'reports' / 'phase4.pdf'), title='Phase 4: MoCA and Entorhinal MRI',
                      pagesize=(595.28, 841.89), leftMargin=44, rightMargin=44, topMargin=42,
                      bottomMargin=46, invariant=1).build(story, onFirstPage=footer, onLaterPages=footer)


def geometry_report(p, heading, table, fig, geo, simple):
    heading('Geometric extension')
    heading('G1. Metric and centroid distances')
    p('The anatomical CSV names 62 hemisphere-specific regions. MRI has 124 columns: one volume and one '
      'thickness for each region. Use 62 log-volume features as the primary view and 62 thickness features as '
      'a parallel sensitivity view. For preprocessed x (log-volume or raw thickness), z = D<super>-1</super>(x − mean), where '
      'D contains feature SDs. Let C be cov(z) and S = 0.95C + 0.05I. The map f(x) = S<super>-1/2</super> z '
      'has Jacobian J = S<super>-1/2</super>D<super>-1</super>; pulling back the Euclidean first fundamental form gives '
      'G(x) = J<super>T</super>IJ = D<super>-1</super>S<super>-1</super>D<super>-1</super>. '
      'In standardized coordinates G = S<super>-1</super>. '
      'The metric is flat; mapped geodesics are straight segments and their length is the norm of the '
      'whitened centroid difference. The condition number is the largest/smallest eigenvalue. This asks '
      'how strongly whole-brain morphology separates status or MoCA strata after downweighting repeated '
      'covariation; a distance has no direction and is different from a signed entorhinal slope.')
    metric = geo['metric']
    p(f'MoCA tertile cutoffs are {metric["tertile_cutpoints"][0]:g} and {metric["tertile_cutpoints"][1]:g}; '
      'ties go to the lower bin so counts can differ. Distance intervals condition on the map and cutoffs. '
      'A bootstrap radius around the centroid difference vector bounds its norm by the triangle inequality, '
      'avoiding the upward bias of percentile intervals computed directly from resampled norms.')
    fig('condition', 'Figure 7. Metric condition in standardized coordinates with 95% refit bootstrap intervals.')
    for name, row in metric['views'].items():
        p(f'{name}: standardized condition {row["condition_standardized"]:.2f} '
          f'{format_ci(row["condition_standardized_ci"])}; condition in input units {row["condition_input"]:.2f} '
          f'{format_ci(row["condition_input_ci"])}. Condition changes with coordinate units.')
        table(f'Table 8. {name}: group centroid distances', ['Pair', 'Group sizes', 'Distance', '95% interval'],
              [[item['pair'], ' / '.join(map(str, item['counts'])), f'{item["distance"]:.3f}', format_ci(item['ci'])]
               for pairs in row['distances'].values() for item in pairs])
    heading('G2. Age geodesic on the morphology sphere')
    geod = geo['geodesic']
    p('Normalize whitened log-volume rows to unit length to isolate morphology direction. For t = age − 75, '
      'the exponential map gives m(t) = cos(st)u + sin(st)v/s, with unit initial point u, tangent v '
      'perpendicular to u and speed s = ||v||. Fit by minimizing squared chord errors: for each speed choose '
      'the orthonormal plane frame via a two-column SVD and profile over speeds that sweep at most half a '
      'circle across the observed ages. This models constant angular change with age and generalizes the '
      'straight-line idea to directions. It asks whether older participants follow a coherent direction of '
      'regional reorganization after removing magnitude. Age differences here are cross-sectional.')
    table('Table 9. Residual sums of squares (smaller is better within a scale)', ['Fit', 'Scale', 'SSE'],
          [['Age geodesic', 'Radians²', f'{geod["angular_sse"]:.3f}'],
           ['Normalized affine morphology OLS on age', 'Radians²', f'{geod["affine_angular_sse"]:.3f}'],
           ['Simple MoCA OLS on entorhinal volume', 'MoCA points²', f'{simple["sse"]:.3f}']])
    p(f'Angular SSE difference (geodesic minus normalized affine) has a paired interval '
      f'{format_ci(geod["angular_sse_difference_ci"])}. Compare these two fits directly; the MoCA OLS SSE '
      'has a different response and units. Phase is atan2 of each point’s tangent and initial-axis projections; '
      f'its correlations with volume and MoCA are {geod["phase_volume_r"]:.3f} {format_ci(geod["phase_volume_ci"])} '
      f'and {geod["phase_moca_r"]:.3f} {format_ci(geod["phase_moca_ci"])}. These CIs fix the fitted frame.')
    p(f'At age 75 the first three coordinates of u are {", ".join(f"{v:.3f}" for v in geod["initial_point"][:3])}, '
      f'and of v are {", ".join(f"{v:.4f}" for v in geod["initial_velocity"][:3])}. '
      f'Speed is {geod["speed"]:.4f} rad/year (95% CI [{geod["speed_ci"][0]:.4f}, {geod["speed_ci"][1]:.4f}]); '
      f'the bootstrap angular radius of the initial direction is {geod["initial_point_95pct_radius"]:.3f} rad. '
      'The JSON gives both full vectors and 95% coordinate intervals in anatomical order.')
    legend = 'Colors: blue normal, orange impaired not MCI, olive MCI, purple dementia.'
    fig('geodesic', 'Figure 8. Fitted phase versus age; vertical dispersion reflects variation in the projection. '+legend)
    heading('G3. Discrete curvature and heat')
    graph = geo['graph']['participant'][0]
    anatomy = geo['graph']['anatomical']
    p('Join participants if either is among the other’s 12 nearest whitened log-volume profiles. '
      'For an unweighted edge ij, graph Forman curvature is 4 − degree(i) − degree(j); node curvature averages '
      'incident edges. Negative values reflect high combined branching, not negative curvature of the flat metric '
      'in G1 or a direct biological measurement. Use the same calculation for the supplied anatomical edges, '
      'a graph of regions rather than participants. For both graphs use the symmetric normalized Laplacian '
      'L = I − D<super>-1/2</super>AD<super>-1/2</super> (zero rows for isolates) and heat kernel H(t) = exp(−tL). '
      'At t = 1 the mean diagonal measures average heat retained at the starting node.')
    table('Table 10. Participant node curvature', ['Status', 'n', 'Mean', '95% conditional CI', 'Median', 'Q1 / Q3'],
          [[name, info['n'], f'{info["mean"]:.2f}', format_ci(ci), f'{info["quartiles"][1]:.2f}',
            f'{info["quartiles"][0]:.2f} / {info["quartiles"][2]:.2f}']
           for name, info, ci in zip(GROUPS, graph['group_curvature'], graph['conditional_group_curvature_ci'])])
    p(f'The rank-based group statistic H = {graph["kruskal_h"]:.2f}, with p = {graph["permutation_p"]:.4f} '
      f'from {PERM:,} permutations of status labels at fixed group sizes on the fixed graph. This tests whether '
      'cognitive status is associated with how centrally or peripherally profiles sit in the network of similar '
      'MRI patterns. As in Phase 3, '
      'use a rank comparison to avoid a normality assumption and report within-group percentile intervals. '
      'The permutation requires exchangeable labels under the null and accounts for the graph being shared; '
      'the conditional intervals resample node values only and do not account for graph estimation. '
      'The JSON also reports ranges after rebuilding the graph on 80% stratified subsamples without replacement. '
      'The small impaired-not-MCI group warrants particular caution.')
    p(f'The graph has {graph["edges"]:,} participant edges with median curvature '
      f'{graph["global_edge_curvature_quantiles"][2]:.0f}, versus {anatomy["edges"]} anatomical edges with median '
      f'{anatomy["edge_curvature_quantiles"][2]:.0f}. Heat retention is {graph["heat_trace_t1_per_node"]:.3f} '
      f'and {anatomy["heat_trace_t1_per_node"]:.3f}, respectively. Anatomy is a supplied fixed graph with '
      f'{anatomy["components"]} component(s) and {anatomy["isolates"]} isolate(s), so no sampling CI is assigned.')
    fig('curvature', 'Figure 9. Node curvature values; vertical offsets within each group spread overlapping marks.')
    heading('G4. Intrinsic spectral embedding')
    p('Embed participants with the first two nonconstant eigenvectors of L, divided by square root degree, '
      'giving right eigenvectors of the random-walk operator. Small eigenvalues represent slow graph diffusion. '
      'Signs are oriented to positive entorhinal-volume correlation. This asks whether the main axes of local '
      'morphology connectivity track the entorhinal/MoCA axis or a different pattern. Compare to PC1 of the '
      'same whitened morphology, which maximizes Euclidean variance.')
    gaps = graph['eigenvalues']
    p(f'First four eigenvalues (including the constant mode): {", ".join(f"{value:.4f}" for value in gaps[:4])}. '
      f'The first nonzero eigenvalue is {gaps[1]:.4f}; the gap after the two displayed modes is '
      f'{graph["two_mode_gap"]:.4f} (central 95% subsample range {format_ci(graph["subsample_gap_range"])}). '
      f'PC1 correlates {graph["pc1_mode_correlations"][0]:.3f} and {graph["pc1_mode_correlations"][1]:.3f} '
      'with these modes. Subsample modes are matched to the full-sample modes by permutation and sign; '
      'nearby eigenvalues allow axis instability.')
    table('Table 11. Pearson r with clinical and regional measures', ['Axis', 'MoCA', 'Volume', 'Thickness'],
          [[f'Mode {i+1}', *[f'{r:.3f} {format_ci(ci)}' for r, ci in zip(values, ranges)]]
           for i, (values, ranges) in enumerate(zip(graph['mode_correlations'], graph['subsample_mode_correlation_ranges']))]
          + [['Euclidean PC1', *[f'{value:.3f}' for value in graph['pc1_correlations']]]])
    p(f'Brackets in Table 11 are central 95% ranges over {graph["subsample_replicates"]} rebuilt subsample graphs '
      'in fixed coordinates. They are stability intervals for modes and gap, not calibrated population confidence intervals.')
    fig('spectral', 'Figure 10. Random-walk coordinates of participant MRI profiles. '+legend)
    heading('G5. Agreement, added information and preprocessing sensitivity')
    table('Table 12. Graph design sensitivity', ['Features', 'k', 'Curvature H (p)', 'Gap', 'Mode 1 r with MoCA'],
          [[item['metric'], item['k'], f'{item["kruskal_h"]:.2f} ({item["permutation_p"]:.4f})',
            f'{item["two_mode_gap"]:.4f}', f'{item["mode_correlations"][0][0]:.3f}']
           for item in geo['graph']['participant']])
    volume_slope = simple['coefficients'][1]['estimate']
    primary = graph['mode_correlations'][0]
    same = np.sign(primary[0]) == np.sign(volume_slope)
    p(f'The volume-oriented first mode has r = {primary[1]:.3f} with volume and r = {primary[0]:.3f} with MoCA; '
      f'the sign of its MoCA association {"agrees" if same else "disagrees"} with the simple entorhinal slope '
      f'({volume_slope:.3f}). The mode–MoCA stability range '
      f'{format_ci(graph["subsample_mode_correlation_ranges"][0][0])} spans zero, so the agreement is weak. '
      'This is not an independent test: the entorhinal '
      'measure contributes to the MRI features and fixes the sign. Centroid separation, age direction, and '
      'group differences in graph branching are different questions from expected score change. '
      'Table 12 varies k with whitening held fixed, compares whitening to standardization alone, and replaces '
      'volume with thickness at the same k. The graph association and gap vary with these choices. '
      'Tables 8 and 10 also show that centroid distance cannot be inferred from the graph rank test.')


def main():
    audit, ids, response, predictors, volumes, thicknesses, group, regression, geometric, anatomical = load_records()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    streams = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(4)]
    results, fits = regression_analysis(ids, response, predictors, regression, streams[0])
    views = {'Log volume': np.log(volumes[geometric]), 'Thickness': thicknesses[geometric]}
    y, g = response[geometric], group[geometric]
    volume, thickness, time = (predictors[term][geometric] for term in (VOL, THICK, AGE))
    metric, coords = metric_analysis(views, g, y, streams[1])
    geodesic, phase = geodesic_analysis(time, unit(coords['Log volume'][1]), y, volume, streams[2])
    graphs, embedding, curvature = graph_analysis(coords, g, y, volume, thickness, anatomical, streams[3])
    geometry = dict(metric=metric, geodesic=geodesic, graph=graphs)
    result = dict(seed=SEED, resamples=dict(participant_bootstrap=BOOT, metric_and_geodesic=399,
                                          graph_subsamples=GRAPH_BOOT, graph_label_permutations=PERM),
                  audit=audit, regression=results, geometry=geometry)
    figures = make_figures(response[regression], predictors[VOL][regression]*100+1500,
                           time, phase, g, fits, results, geometry, embedding, curvature)
    build_report(result, figures)
    (OUT / 'phase4_results.json').write_text(
        json.dumps(result, default=lambda value: value.tolist(), ensure_ascii=False, allow_nan=False, indent=2)+'\n',
        encoding='utf-8')
    print(f'Phase 4: {audit["regression"]} regression rows; {audit["geometric"]} geometric rows.')
    return result


if __name__ == '__main__':
    main()
