#!/usr/bin/env python3
"""Reproducible inference for the age-65+ linked NACC subset."""
import itertools
import json
import math
import random
import shutil
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import scipy
import numpy as np
from scipy import stats
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Flowable

from phase1_analysis import chart_box, quantile
from phase2_analysis import read_csv, num, STATUS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'phase3'
FIG = ROOT / 'figures' / 'phase3'
SEED = 42
RESAMPLES = 10000


def load_records(include_audit=False):
    uds = read_csv(ROOT / 'data' / 'udslong_imputed.csv')
    mri = read_csv(ROOT / 'data' / 'mriscanclean.csv')
    assert len({row['NACCID'] for row in uds}) == len(uds)
    assert len({row['NACCID'] for row in mri}) == len(mri)
    scans = {row['NACCID']: row for row in mri}
    records = []
    for row in uds:
        scan = scans.get(row['NACCID'])
        if scan is None:
            continue
        assert num(row['NACCUDSD']) == num(scan['NACCUDSD'])
        age, moca = num(row['NACCAGE']), num(row['MOCATOTS'])
        left, right = num(scan['LH_ENTORHINAL_GVOL']), num(scan['RH_ENTORHINAL_GVOL'])
        if age is None or age < 65:
            continue
        records.append({'age': age, 'moca': moca if moca is not None and 0 <= moca <= 30 else None,
                        'volume': (left + right) / 2 if left and right and left > 0 and right > 0 else None,
                        'group': int(float(row['NACCUDSD'])), 'sex': int(float(row['SEX']))})
    audit = dict(uds=len(uds), mri=len(mri), linked=len({row['NACCID'] for row in uds} & scans.keys()),
                 age_eligible=len(records), invalid_moca=sum(row['moca'] is None for row in records),
                 invalid_volume=sum(row['volume'] is None for row in records))
    return (records, audit) if include_audit else records


def bootstrap_interval(values, statistic, generator):
    estimates = sorted(statistic(generator.choices(values, k=len(values))) for _ in range(RESAMPLES))
    return quantile(estimates, .025), quantile(estimates, .975)


def shapiro(values):
    result = stats.shapiro(values)
    return {'n': len(values), 'W': float(result.statistic), 'p_value': float(result.pvalue),
            'interpretation': 'Reject normality' if result.pvalue < .05 else 'Do not reject normality'}


def shift_inversion(first, second, alpha):
    """Test inversion at every distinct difference and in each intervening gap."""
    values_first, counts_first = np.unique(first, return_counts=True)
    values_second, counts_second = np.unique(second, return_counts=True)
    ratios = [float(value).as_integer_ratio() for value in [*values_first, *values_second]]
    scale = max(den for _, den in ratios)
    units = np.array([num * (scale // den) for num, den in ratios], dtype=object)
    split = len(values_first)
    knots, index = np.unique((units[:split, None] - units[None, split:]).ravel(), return_inverse=True)
    weights = counts_first[:, None] * counts_second
    mass = np.bincount(index, weights.ravel())
    extra_ties = np.bincount(index, (3 * weights * (counts_first[:, None] + counts_second)).ravel())
    base_ties = sum((counts**3 - counts).sum() for counts in (counts_first, counts_second))
    size = len(first) + len(second)
    pairs = len(first) * len(second)
    cumulative = np.cumsum(mass)

    def accepted(u, ties):
        variance = pairs / 12 * (size + 1 - ties / (size * (size - 1)))
        distance = np.maximum(0, abs(u - pairs / 2) - .5)
        return distance <= stats.norm.ppf(1 - alpha / 2) * np.sqrt(np.maximum(0, variance))

    keeps = np.empty(2 * len(knots) + 1, dtype=bool)
    keeps[::2] = accepted(np.r_[0, cumulative], base_ties)
    keeps[1::2] = accepted(cumulative - mass / 2, base_ties + extra_ties)
    bounds = np.flatnonzero(np.diff(np.r_[False, keeps, False])).reshape(-1, 2)
    return [{'lower': None if start == 0 else knots[(start-1)//2]/scale,
             'upper': None if stop == len(keeps) else knots[(stop-1)//2]/scale,
             'lower_closed': bool(start % 2), 'upper_closed': bool(stop % 2 == 0)}
            for start, stop in bounds]


def rank_comparison(first, second, family_size=1):
    result = stats.mannwhitneyu(first, second, alternative='two-sided', method='asymptotic', use_continuity=True)
    estimate = statistics.median(left - right for left in first for right in second)
    intervals = shift_inversion(first, second, .05 / family_size)
    lower, upper = intervals[0]['lower'], intervals[-1]['upper']
    return {'test': 'Mann-Whitney U', 'n_first': len(first), 'n_second': len(second),
            'U': float(result.statistic), 'p': float(result.pvalue),
            'effect_size_rank_biserial': 2 * float(result.statistic) / (len(first) * len(second)) - 1,
            'hodges_lehmann_shift': estimate,
            'ci_lower': lower, 'ci_upper': upper,
            'ci_components': intervals, 'ci_level': 1 - .05 / family_size,
            'ci_method': 'Inversion of continuity- and tie-corrected asymptotic Mann-Whitney tests under a common shift'}


def welch_anova(arrays):
    sizes = np.array(list(map(len, arrays)))
    means = np.array(list(map(statistics.mean, arrays)))
    weights = sizes / np.array(list(map(statistics.variance, arrays)))
    count = len(arrays)
    term = np.sum((1 - weights / weights.sum())**2 / (sizes - 1))
    df1, df2 = count - 1, (count**2 - 1) / (3 * term)
    numerator = np.sum(weights * (means - np.average(means, weights=weights))**2) / df1
    statistic = numerator / (1 + 2 * (count - 2) * term / (count**2 - 1))
    return {'F': float(statistic), 'df_num': df1, 'df_den': float(df2),
            'p_value': float(stats.f.sf(statistic, df1, df2))}


def mean_difference(first, second):
    first_variance = statistics.variance(first) / len(first)
    second_variance = statistics.variance(second) / len(second)
    se = math.sqrt(first_variance + second_variance)
    df = se**4 / (first_variance**2/(len(first)-1) + second_variance**2/(len(second)-1))
    estimate = statistics.mean(first) - statistics.mean(second)
    margin = stats.t.ppf(.975, df) * se
    return {'estimate': estimate, 'n_first': len(first), 'n_second': len(second),
            'theoretical_se': se, 'df': df, 'p_value': float(2 * stats.t.sf(abs(estimate / se), df)),
            'welch_ci': [estimate - margin, estimate + margin]}


def sampling_analysis(groups):
    first, second = groups[1], groups[4]
    result = mean_difference(first, second)
    generator = np.random.default_rng(SEED)
    def resample(values):
        return generator.choice(values, size=(RESAMPLES, len(values))).mean(axis=1)
    estimates = resample(first) - resample(second)
    empirical_se = float(estimates.std(ddof=1))
    result.update(bootstrap_ci=np.quantile(estimates, [.025, .975]).tolist(),
                  empirical_se=empirical_se, se_ratio=empirical_se/result['theoretical_se'],
                  bootstrap_center=float(estimates.mean()), bootstrap_skewness=float(stats.skew(estimates)),
                  resamples=RESAMPLES, seed=SEED)
    return result, estimates


def sampling_figure(result, estimates, path):
    heights, edges = np.histogram(estimates, bins=30, density=True)
    theoretical = stats.norm.pdf(np.linspace(edges[0], edges[-1], 121),
                                result['estimate'], result['theoretical_se'])
    scale = 255 / max(max(heights), max(theoretical))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420" viewBox="0 0 900 420">',
           '<rect width="900" height="420" fill="#ffffff"/>',
           '<text x="450" y="34" text-anchor="middle" font-size="22">Sampling distribution of the volume mean difference</text>',
           '<text x="450" y="62" text-anchor="middle" font-size="15">Blue: participant bootstrap; orange: normal reference using theoretical SE</text>',
           '<text transform="translate(30,200) rotate(-90)" text-anchor="middle" font-size="15">Density</text>',
           '<text x="450" y="397" text-anchor="middle" font-size="16">Normal cognition minus dementia (mm3)</text>']
    for index, height in enumerate(heights):
        svg.append(f'<rect x="{85+25*index}" y="{340-height*scale}" width="24" height="{height*scale}" fill="#247ba0"/>')
    for index, (left, right) in enumerate(zip(theoretical, theoretical[1:])):
        svg.append(f'<line x1="{85+6.25*index}" y1="{340-left*scale}" x2="{85+6.25*(index+1)}" y2="{340-right*scale}" stroke="#e08129" stroke-width="3"/>')
    for index in range(6):
        position = 85 + 150 * index
        svg.append(f'<text x="{position}" y="363" text-anchor="middle" font-size="14">{edges[index*6]:.0f}</text>')
    for density in np.linspace(0, 255 / scale, 4):
        position = 340 - density * scale
        svg.append(f'<text x="79" y="{position+4}" text-anchor="end" font-size="11">{density:.3f}</text>')
    path.write_text('\n'.join(svg + ['</svg>']), encoding='utf-8')


def prevalence_difference(item):
    first, second = item['lower_prevalence'], item['upper_prevalence']
    first_ci, second_ci = [stats.binomtest(item[f'{side}_cases'], item[f'{side}_n'])
                           .proportion_ci(method='wilson') for side in ('lower', 'upper')]
    estimate = first - second
    return {'estimate': estimate, 'method': 'Newcombe hybrid score (Wilson), 95%, conditional on the observed cutpoint',
            'ci': [estimate - math.hypot(first - first_ci.low, second_ci.high - second),
                   estimate + math.hypot(first_ci.high - first, second - second_ci.low)]}


def moca_sensitivity(records):
    valid = [row for row in records if row['moca'] is not None]
    is_integer = lambda value: float(value).is_integer()
    results = {}
    for name, rows in (
        ('As supplied', valid),
        ('Rounded (half up)', [dict(row, moca=math.floor(row['moca'] + .5)) for row in valid]),
        ('Integer scores only', [row for row in valid if is_integer(row['moca'])]),
    ):
        groups = [[row['moca'] for row in rows if row['group'] == group] for group in STATUS]
        results[name] = {'n': len(rows), 'group_ns': dict(zip(STATUS, map(len, groups))),
                         'kruskal_p': float(stats.kruskal(*groups).pvalue), 'welch': welch_anova(groups),
                         'normal_vs_dementia': rank_comparison(groups[0], groups[3]),
                         'mci_vs_dementia': rank_comparison(groups[2], groups[3]),
                         'moCA_volume': correlation(rows, 'moca', 'volume', 'MoCA vs volume')}
    return {'fractional_n': sum(not is_integer(row['moca']) for row in valid),
            'fractional_by_group': {group: sum(row['group'] == group and not is_integer(row['moca']) for row in valid)
                                    for group in STATUS}, 'scenarios': results}


def group_test(groups, variable, normality):
    arrays = [groups[code] for code in range(1, 5)]
    use_anova = variable == 'volume' and all(normality[str(code)]['p_value'] >= .05 for code in range(1, 5))
    levene = stats.levene(*arrays, center='median')
    if levene.pvalue < .05:
        use_anova = False
    result = stats.f_oneway(*arrays) if use_anova else stats.kruskal(*arrays)
    total = sum(map(len, arrays))
    output = {'test': 'One-way ANOVA' if use_anova else 'Kruskal-Wallis H',
              'statistic': float(result.statistic), 'p_value': float(result.pvalue), 'df': 3,
              'group_ns': {str(code): len(groups[code]) for code in groups},
              'group_medians': {str(code): statistics.median(groups[code]) for code in groups}, 'posthoc': []}
    output['levene_median_centered'] = {'statistic': float(levene.statistic), 'p_value': float(levene.pvalue)}
    output['welch_anova'] = welch_anova(arrays)
    if use_anova:
        grand = statistics.mean(value for array in arrays for value in array)
        between = sum(len(array) * (statistics.mean(array) - grand) ** 2 for array in arrays)
        total_ss = sum((value - grand) ** 2 for array in arrays for value in array)
        output['effect_size_eta_squared'] = between / total_ss
        if result.pvalue < .05:
            tukey = stats.tukey_hsd(*arrays)
            intervals = tukey.confidence_interval()
            for first, second in itertools.combinations(range(4), 2):
                output['posthoc'].append({'pair': f'{first+1}vs{second+1}', 'n_first': len(arrays[first]),
                    'n_second': len(arrays[second]), 'mean_difference': float(tukey.statistic[first, second]),
                    'p_adjusted': float(tukey.pvalue[first, second]), 'ci_lower': float(intervals.low[first, second]),
                    'ci_upper': float(intervals.high[first, second]), 'significant': bool(tukey.pvalue[first, second] < .05)})
    else:
        output['H'] = float(result.statistic)
        output['effect_size_epsilon_squared'] = (float(result.statistic) - 3) / (total - 4)
        if result.pvalue < .05:
            for first, second in itertools.combinations(range(1, 5), 2):
                comparison = rank_comparison(groups[first], groups[second], family_size=6)
                comparison.update({'pair': f'{first}vs{second}', 'p_adjusted': min(1., comparison['p'] * 6),
                                   'significant': comparison['p'] < .05 / 6})
                output['posthoc'].append(comparison)
    return output


def correlation(records, first, second, label):
    pairs = [(row[first], row[second]) for row in records if row[first] is not None and row[second] is not None]
    rho, p_value = stats.spearmanr([pair[0] for pair in pairs], [pair[1] for pair in pairs])
    if len(pairs) > 3 and abs(rho) < 1:
        z = math.atanh(rho)
        margin = stats.norm.ppf(.975) / math.sqrt(len(pairs)-3)
        lower, upper = math.tanh(z-margin), math.tanh(z+margin)
    else:
        lower, upper = None, None
    return {'variables': label, 'method': 'Spearman', 'n': len(pairs), 'rho': float(rho),
            'p_value': float(p_value), 'ci_lower': lower, 'ci_upper': upper,
            'ci_method': 'Approximate Fisher z interval; limited accuracy for small samples and ties'}


def stratified_analyses(records):
    generator = random.Random(SEED + 1)
    sex_results = {}
    for code, label in ((1, 'Male'), (2, 'Female')):
        subset = [row for row in records if row['sex'] == code and row['moca'] is not None]
        arrays = [[row['moca'] for row in subset if row['group'] == group] for group in STATUS]
        result = stats.kruskal(*arrays)
        sex_results[label] = {'n': len(subset), 'group_ns': {str(group): len(array) for group, array in zip(STATUS, arrays)},
                              'H': float(result.statistic), 'df': 3, 'p_value': float(result.pvalue)}
    def rank_effect(first, second):
        return 2 * float(stats.mannwhitneyu(first, second, method='asymptotic').statistic) / (len(first)*len(second)) - 1
    contrast = {group: [row for row in records if row['group'] == group and row['sex'] in (1,2) and row['moca'] is not None] for group in (1,4)}
    def heterogeneity(rows):
        effects = []
        for sex in (1,2):
            first = [row['moca'] for row in rows[1] if row['sex'] == sex]
            second = [row['moca'] for row in rows[4] if row['sex'] == sex]
            effects.append(rank_effect(first, second))
        return effects[0] - effects[1], effects
    observed, effects = heterogeneity(contrast)
    exceed = 0
    for _ in range(2000):
        permuted = {}
        for group, rows in contrast.items():
            sexes = [row['sex'] for row in rows]; generator.shuffle(sexes)
            permuted[group] = [{'sex': sex, 'moca': row['moca']} for row, sex in zip(rows, sexes)]
        difference, _ = heterogeneity(permuted)
        exceed += abs(difference) >= abs(observed) - 1e-12
    sex_results['interaction_normal_vs_dementia'] = {'method': 'Two-sided permutation test of male-minus-female rank-biserial contrast; sex labels shuffled within status group',
        'male_rank_biserial': effects[0], 'female_rank_biserial': effects[1], 'difference': observed,
        'permutations': 2000, 'seed': SEED+1, 'p_value': (exceed+1)/2001}
    age_results = {}
    for label, predicate in [('65-74', lambda age: age < 75), ('75+', lambda age: age >= 75)]:
        age_results[label] = correlation([row for row in records if predicate(row['age'])], 'moca', 'volume', 'MoCA vs volume')
    first, second = age_results['65-74'], age_results['75+']
    difference_z = (math.atanh(first['rho']) - math.atanh(second['rho'])) / math.sqrt(1/(first['n']-3)+1/(second['n']-3))
    age_results['heterogeneity'] = {'method': 'Approximate Fisher z comparison of independent Spearman correlations; ties may affect accuracy',
                                    'z': difference_z, 'p_value': float(2*stats.norm.sf(abs(difference_z)))}
    valid = [row for row in records if row['volume'] is not None and row['group'] in STATUS]
    volumes = [row['volume'] for row in valid]
    cuts = [quantile(volumes, fraction) for fraction in (1/3, .5, 2/3)]
    sensitivity = {'method': 'MCI/dementia prevalence at or below versus above each volume cutpoint; ties assigned below', 'contrasts': []}
    for fraction, cut in zip(('lower tertile','median','upper tertile'), cuts):
        lower = [row for row in valid if row['volume'] <= cut]; upper = [row for row in valid if row['volume'] > cut]
        lower_count = sum(row['group'] in (3,4) for row in lower); upper_count = sum(row['group'] in (3,4) for row in upper)
        sensitivity['contrasts'].append({'cutpoint': fraction, 'volume_mm3': cut, 'lower_n': len(lower), 'upper_n': len(upper),
                                        'lower_cases': lower_count, 'upper_cases': upper_count,
                                        'lower_prevalence': lower_count/len(lower), 'upper_prevalence': upper_count/len(upper),
                                        'prevalence_difference': lower_count/len(lower)-upper_count/len(upper)})
    return sex_results, age_results, sensitivity


def scatter(records, path):
    pairs = [row for row in records if row['moca'] is not None and row['volume'] is not None]
    low, high = min(row['volume'] for row in pairs), max(row['volume'] for row in pairs)
    palette = {1:'#247ba0', 2:'#e09f3e', 3:'#7b5ea7', 4:'#d1495b'}
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="560" viewBox="0 0 900 560">',
               '<rect width="900" height="560" fill="#ffffff"/>',
               '<text x="450" y="35" text-anchor="middle" font-size="20">MoCA and entorhinal volume by cognitive status</text>']
    for tick in range(5):
        x = 90 + 740*tick/4
        y = 470 - 380*tick/4
        content.extend([f'<line x1="{x}" y1="90" x2="{x}" y2="470" stroke="#e5eaf0"/>',
                        f'<line x1="90" y1="{y}" x2="830" y2="{y}" stroke="#e5eaf0"/>',
                        f'<text x="{x}" y="492" text-anchor="middle" font-size="12">{low+(high-low)*tick/4:.0f}</text>',
                        f'<text x="80" y="{y+4}" text-anchor="end" font-size="12">{30*tick/4:.1f}</text>'])
    for row in pairs:
        x = 90 + 740 * (row['volume']-low)/(high-low)
        y = 470 - 380 * row['moca']/30
        content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="{palette[row["group"]]}" fill-opacity="0.55"/>')
    for index, code in enumerate(STATUS):
        content.append(f'<text x="{120+190*index}" y="70" text-anchor="middle" font-size="12" fill="{palette[code]}">{escape(STATUS[code])}</text>')
    content.extend(['<text x="450" y="535" text-anchor="middle" font-size="14">Bilateral mean volume (mm3)</text>',
                    '<text transform="translate(20,280) rotate(-90)" text-anchor="middle" font-size="14">MOCATOTS</text>', '</svg>'])
    path.write_text('\n'.join(content), encoding='utf-8')


def build_report(result):
    import xml.etree.ElementTree as ET
    import re
    class SVG(Flowable):
        def __init__(self, path):
            super().__init__(); self.root = ET.parse(path).getroot()
            view = [float(value) for value in self.root.attrib['viewBox'].split()]
            self.scale = min(165*mm/view[2], 95*mm/view[3]); self.width = view[2]*self.scale; self.height = view[3]*self.scale
        def draw(self):
            canvas = self.canv; canvas.saveState(); canvas.translate(0, self.height); canvas.scale(self.scale, -self.scale)
            for element in self.root:
                attr = element.attrib; tag = element.tag.rsplit('}', 1)[-1]
                def color(name, default=None):
                    value = attr.get(name, default)
                    return colors.HexColor(value) if value and value.startswith('#') else None
                fill, stroke = color('fill'), color('stroke')
                if fill: canvas.setFillColor(fill)
                if stroke: canvas.setStrokeColor(stroke)
                canvas.setLineWidth(float(attr.get('stroke-width', 1)))
                if tag == 'rect' and attr.get('width', '').replace('.', '', 1).isdigit():
                    canvas.rect(float(attr.get('x',0)), float(attr.get('y',0)), float(attr['width']), float(attr['height']), fill=int(bool(fill)), stroke=int(bool(stroke)))
                elif tag == 'line' and stroke:
                    canvas.line(float(attr['x1']),float(attr['y1']),float(attr['x2']),float(attr['y2']))
                elif tag == 'circle' and fill:
                    canvas.circle(float(attr['cx']),float(attr['cy']),float(attr['r']), fill=1,stroke=0)
                elif tag == 'text' and element.text:
                    transform = attr.get('transform',''); match = re.search(r'translate\(([\d.]+),([\d.]+)\)', transform)
                    x,y = (float(match.group(1)),float(match.group(2))) if match else (float(attr.get('x',0)),float(attr.get('y',0)))
                    canvas.saveState(); canvas.translate(x,y)
                    if 'rotate(-90)' in transform: canvas.rotate(90)
                    canvas.scale(1,-1); canvas.setFillColor(fill or colors.black); canvas.setFont('Helvetica',float(attr.get('font-size',12)))
                    anchor = attr.get('text-anchor'); draw = canvas.drawCentredString if anchor == 'middle' else canvas.drawRightString if anchor == 'end' else canvas.drawString
                    draw(0,0,element.text); canvas.restoreState()
            canvas.restoreState()
    styles = getSampleStyleSheet(); story=[]
    def paragraph(value, style='BodyText'):
        spacing = Spacer(1, 4*mm)
        spacing.keepWithNext = style.startswith('Heading')
        story.extend([Paragraph(value, styles[style]), spacing])
    def table(headers, rows, widths):
        item = Table([headers] + rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        item.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#176b87')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),7),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#dce5eb')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eef5f8')]),('ALIGN',(1,1),(-1,-1),'RIGHT'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.extend([item, Spacer(1,4*mm)])
    def fmt(value): return 'NA' if value is None else f'{value:.3g}'
    def span(bounds): return ' to '.join(map(fmt, bounds))
    def rank_span(item):
        if 'ci_components' not in item:
            return span([item['ci_lower'], item['ci_upper']])
        return ' U '.join(
            ('[' if part['lower_closed'] else '(') + fmt(part['lower']) + ', ' +
            fmt(part['upper']) + (']' if part['upper_closed'] else ')')
            for part in item['ci_components'])
    paragraph('Phase 3: Hypothesis Testing and Confidence Intervals', 'Title')
    paragraph('Study Design &amp; Methods', 'Heading2')
    audit = result['cohort_audit']
    paragraph(f"UDS contains {audit['uds']} rows and MRI contains {audit['mri']}; {audit['linked']} IDs link. "
              f"Of {audit['age_eligible']} eligible participants, {audit['invalid_moca']} have invalid MoCA and "
              f"{audit['invalid_volume']} have invalid bilateral volume. Each file supplies one record per ID. "
              "No visit or scan dates are available to verify baseline or timing. Resampling is at participant level.")
    paragraph(f"The linked cohort contains {result['design']['n']} participants aged 65 or older. Bilateral volume is the mean of positive left and right values. MoCA scores outside 0–30 are excluded. Tests are two-sided, alpha=0.05. Python {sys.version.split()[0]}, SciPy {scipy.__version__}, ReportLab {reportlab.Version}. Bootstrap percentile intervals use {RESAMPLES:,} resamples and seed {SEED}.")
    paragraph('Normality Assessment', 'Heading2')
    for name, item in result['normality_assessment']['overall'].items():
        paragraph(f"{name}: Shapiro-Wilk W={item['W']:.3f}, p={fmt(item['p_value'])}, n={item['n']}; {item['interpretation']}. Shapiro-Wilk is sensitive to departures at large sample sizes; failure to reject is not proof of normality.")
    table(['Volume group','n','W','p'], [[STATUS[int(code)],str(item['n']),fmt(item['W']),fmt(item['p_value'])] for code,item in result['normality_assessment']['volume_by_group'].items()], [72*mm,25*mm,30*mm,35*mm])
    paragraph('Group Comparisons', 'Heading2')
    paragraph('Kruskal-Wallis: H0: group distributions are identical; H1: the distributions differ in a way reflected by ranks. Shape or spread can contribute to rejection, so this is neither a test of equal means nor, without comparable shapes, a test of equal medians. Welch and classical ANOVA: H0: all group means are equal; H1: at least one mean differs. Welch allows unequal variances. Median-centered Levene: H0: group variances are equal; H1: at least one differs.')
    table(['Measure','Levene p','Welch F','df numerator','df denominator','Welch p'],
          [[label,fmt(item['levene_median_centered']['p_value']),fmt(item['welch_anova']['F']),
            fmt(item['welch_anova']['df_num']),fmt(item['welch_anova']['df_den']),fmt(item['welch_anova']['p_value'])]
           for label, item in [('MoCA', result['group_comparison_moca']), ('Volume', result['group_comparison_volume'])]],
          [32*mm,25*mm,25*mm,25*mm,30*mm,25*mm])
    for key, label in [('group_comparison_moca','MoCA'),('group_comparison_volume','Volume')]:
        item=result[key]
        effect=item.get('effect_size_epsilon_squared', item.get('effect_size_eta_squared'))
        paragraph(f"{label}: {item['test']}, statistic={item['statistic']:.3f}, df=3, p={fmt(item['p_value'])}, effect size={effect:.3f}. Group sizes: " + ', '.join(f"{code}: {count}" for code,count in item['group_ns'].items()) + '.')
        story.append(SVG(FIG/('moca_by_group_boxplot.svg' if key.endswith('moca') else 'volume_by_group_boxplot.svg')))
    paragraph('Post-hoc Pairwise Tests', 'Heading2')
    paragraph('Mann-Whitney: H0: both distributions are identical at shift zero; H1: they differ in the ordering detected by ranks. Under a common-shift model, invert the same two-sided test at candidate shifts, recomputing the tie correction after each shift and applying continuity correction. Six post-hoc comparisons use Bonferroni adjusted p-values and matching 99.167% individual intervals (95% family confidence). Key contrasts below use unadjusted 95% intervals with raw p-values. If Tukey HSD is used, H0 is equal pair means and H1 is unequal means; Tukey intervals are simultaneous.')
    for key,label in [('group_comparison_moca','MoCA'),('group_comparison_volume','Volume')]:
        rows=[]
        for item in result[key]['posthoc']:
            rows.append([item['pair'],f"{item['n_first']}/{item['n_second']}",fmt(item.get('U',item.get('mean_difference'))),fmt(item.get('p')),fmt(item['p_adjusted']),Paragraph(rank_span(item), styles['BodyText'])])
        paragraph(label, 'Heading3')
        if rows: table(['Pair','n1/n2','U or diff.','p','adjusted p','Simultaneous CI'],rows,[22*mm,25*mm,25*mm,22*mm,28*mm,40*mm])
        else: paragraph('Omnibus test not significant; post-hoc tests were not performed.')
    paragraph('Correlation Analysis', 'Heading2')
    paragraph('Spearman: H0: population rank correlation is zero; H1: it is nonzero. Correlations use pairwise complete observations. Fisher z intervals are approximate, especially for small groups and ties; p-values are asymptotic and exploratory. Shapiro-Wilk: H0: normality; H1: departure from normality.')
    table(['Comparison','n','rho','p','95% CI'],[[item['variables'],str(item['n']),fmt(item['rho']),fmt(item['p_value']),f"{fmt(item['ci_lower'])} to {fmt(item['ci_upper'])}"] for item in result['correlations']],[68*mm,16*mm,20*mm,23*mm,35*mm])
    story.append(SVG(FIG/'moca_volume_scatter_by_group.svg'))
    paragraph('Confidence Intervals', 'Heading2')
    paragraph('MoCA intervals estimate group medians. Volume intervals estimate group means; group-specific Shapiro-Wilk results determine t or percentile bootstrap intervals. The normal-group MoCA bootstrap interval collapses to a single value because of ties; it should not be interpreted as zero uncertainty.')
    table(['Group','Measure','n','Estimate','95% CI','Width'],[[str(item['group']),item['variable'],str(item['n']),fmt(item['value']),f"{fmt(item['ci_lower'])} to {fmt(item['ci_upper'])}",fmt(item['ci_width'])] for item in result['confidence_intervals']],[17*mm,38*mm,14*mm,25*mm,48*mm,20*mm])
    paragraph('Key Clinical Contrasts', 'Heading2')
    paragraph('Positive shifts and rank-biserial effects mean the first group tends to have higher values. The Hodges-Lehmann estimator is the median of all between-group pairwise differences; it is not generally the difference of group medians. Its interval assumes a common shift for that interpretation.')
    table(['Contrast','n1/n2','U','p','rank biserial','Shift (95% CI)'],[[name.replace('_',' '),f"{item['n_first']}/{item['n_second']}",fmt(item['U']),fmt(item['p']),fmt(item['effect_size_rank_biserial']),Paragraph(f"{fmt(item['hodges_lehmann_shift'])}: {rank_span(item)}", styles['BodyText'])] for name,item in result['key_contrasts'].items()],[46*mm,22*mm,20*mm,20*mm,24*mm,40*mm])
    paragraph('Sampling Distribution and Differences', 'Heading2')
    sampling = result['sampling_distribution_volume_mean_difference']
    paragraph(f"Normal minus dementia mean volume: {fmt(sampling['estimate'])} mm3 (n={sampling['n_first']} and {sampling['n_second']}). Welch t test: H0: mean difference = 0; H1: mean difference is nonzero (p={fmt(sampling['p_value'])}).")
    table(['95% interval method','Limits (mm3)','Width (mm3)'],
          [[label, span(sampling[key]), fmt(sampling[key][1]-sampling[key][0])]
           for label, key in [('Welch t', 'welch_ci'), ('Percentile bootstrap', 'bootstrap_ci')]],
          [62*mm,55*mm,45*mm])
    paragraph(f"Each of {RESAMPLES:,} replicates independently resamples participants with replacement within each group at its original size. Empirical SE (SD of replicates) = {fmt(sampling['empirical_se'])} mm3; theoretical plug-in SE sqrt(s1^2/n1 + s2^2/n2) = {fmt(sampling['theoretical_se'])} mm3. Their ratio is {fmt(sampling['se_ratio'])}; the bootstrap mean is {fmt(sampling['bootstrap_center'])} and skewness is {fmt(sampling['bootstrap_skewness'])}. The two SEs summarize the spread of the same mean difference estimator.")
    story.append(SVG(FIG/'volume_mean_difference_sampling.svg'))
    proportion = result['phase2_prevalence_difference']
    paragraph(f"Phase 2 median split: prevalence of MCI or dementia at or below versus above the volume median differs by {fmt(100*proportion['estimate'])} percentage points (95% Newcombe-Wilson CI: {span([100*x for x in proportion['ci']])} points). The interval treats the observed cutpoint as fixed.")
    paragraph('Sensitivity to Fractional MoCA Scores', 'Heading2')
    moca = result['sensitivity_fractional_moca']
    paragraph(f"{moca['fractional_n']} valid scores have a fractional part. We compare supplied scores, rounding to the nearest integer (half up), and excluding fractional scores. Exclusion changes the cohort; the imputation mask is unavailable.")
    table(['Scenario','n','KW p','Welch p','Normal shift','MCI shift','MoCA-volume rho'],
          [[name, str(item['n']), fmt(item['kruskal_p']), fmt(item['welch']['p_value']),
            fmt(item['normal_vs_dementia']['hodges_lehmann_shift']), fmt(item['mci_vs_dementia']['hodges_lehmann_shift']),
            fmt(item['moCA_volume']['rho'])] for name, item in moca['scenarios'].items()],
          [42*mm,12*mm,20*mm,20*mm,22*mm,20*mm,30*mm])
    paragraph('The omnibus conclusions are unchanged across the three scenarios. Rounding preserves the two reported shift estimates; excluding fractional scores increases each estimate by one point. The MoCA-volume association remains positive.')
    paragraph('Stratified and Sensitivity Analyses', 'Heading2')
    sex=result['stratified_analysis_sex']; interaction=sex['interaction_normal_vs_dementia']
    paragraph(f"MoCA Kruskal-Wallis: males H={sex['Male']['H']:.2f}, p={fmt(sex['Male']['p_value'])}, n={sex['Male']['n']}; females H={sex['Female']['H']:.2f}, p={fmt(sex['Female']['p_value'])}, n={sex['Female']['n']}. A 2,000-permutation test of sex heterogeneity in the normal-versus-dementia rank-biserial contrast gives male minus female={interaction['difference']:.3f}, p={fmt(interaction['p_value'])}. This assesses one contrast, not a global four-group interaction.")
    age=result['stratified_analysis_age']; paragraph(f"MoCA-volume Spearman rho: age 65–74 = {age['65-74']['rho']:.3f} (n={age['65-74']['n']}), age 75+ = {age['75+']['rho']:.3f} (n={age['75+']['n']}); approximate Fisher comparison p={fmt(age['heterogeneity']['p_value'])}. These exploratory tests are not multiplicity adjusted.")
    paragraph('Sex permutation test: H0: sex labels are exchangeable within cognitive status; H1: the observed sex difference in the rank contrast is unusually large under exchangeability. Age comparison: H0: both age strata have the same rank correlation; H1: the correlations differ.')
    table(['Volume cut','mm3','Lower n','Upper n','Lower rate','Upper rate'],[[item['cutpoint'],fmt(item['volume_mm3']),str(item['lower_n']),str(item['upper_n']),fmt(item['lower_prevalence']),fmt(item['upper_prevalence'])] for item in result['sensitivity_volume_cutpoint']['contrasts']],[32*mm,24*mm,24*mm,24*mm,29*mm,29*mm])
    paragraph('Rates are the observed proportions classified as MCI or dementia below and above each cutpoint. The cutpoints and comparisons are exploratory; they do not establish predictive performance.')
    paragraph('Interpretation &amp; Limitations', 'Heading2')
    normal=result['key_contrasts']['normal_vs_dementia_moca']; mci=result['key_contrasts']['mci_vs_dementia_moca']; overall=result['correlations'][0]
    paragraph(f"The normal and dementia groups have MoCA medians of {result['group_comparison_moca']['group_medians']['1']:.1f} and {result['group_comparison_moca']['group_medians']['4']:.1f} points. The estimated normal-minus-dementia pairwise shift is {normal['hodges_lehmann_shift']:.1f} points (95% CI {normal['ci_lower']:.1f} to {normal['ci_upper']:.1f}); the MCI-minus-dementia shift is {mci['hodges_lehmann_shift']:.1f} points (95% CI {mci['ci_lower']:.1f} to {mci['ci_upper']:.1f}). Overall MoCA and volume have a positive Spearman association (rho={overall['rho']:.3f}); the analysis does not establish the clinical importance of these differences.")
    paragraph('Associations and group differences do not establish causation. Statistical significance does not establish clinical importance. This selected observational clinical/research sample is not representative of all older adults; survivor and selection biases are possible. UDS and MRI dates and the imputation procedure are unavailable. Status is related to cognitive assessment, so group comparisons are not independent diagnostic validation. Group 2 is small, limiting rank-test approximations and confidence-interval precision. Tests of within-group normality and exploratory correlations are not corrected for multiplicity. Results are unadjusted for age, sex, education, and other potential confounders.')
    doc=SimpleDocTemplate(str(OUT/'report_phase3.pdf'),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=20*mm,bottomMargin=20*mm,title='Phase 3: Hypothesis Testing and Confidence Intervals')
    def page_number(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.drawRightString(190*mm, 12*mm, str(doc.page))
    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    records, audit = load_records(include_audit=True); generator = random.Random(SEED)
    groups = {variable: {code: [row[variable] for row in records if row['group'] == code and row[variable] is not None] for code in STATUS} for variable in ('moca','volume')}
    overall = {name: shapiro([row[key] for row in records if row[key] is not None]) for name,key in [('MOCATOTS','moca'),('Volume','volume')]}
    normality = {str(code): shapiro(groups['volume'][code]) for code in STATUS}
    comparisons = {variable: group_test(groups[variable], variable, normality) for variable in groups}
    correlations = [correlation(records,'moca','volume','MoCA vs volume')]
    correlations.extend(correlation([row for row in records if row['group'] == code], 'moca','volume', f'MoCA vs volume: group {code}') for code in STATUS)
    correlations.extend([correlation(records,'moca','age','MoCA vs age'),correlation(records,'volume','age','Volume vs age')])
    intervals=[]
    for code in STATUS:
        for variable in ('moca','volume'):
            values=groups[variable][code]; measure=statistics.median if variable == 'moca' else statistics.mean
            if variable == 'volume' and normality[str(code)]['p_value'] >= .05:
                estimate=measure(values); margin=stats.t.ppf(.975,len(values)-1)*stats.sem(values); lower,upper=estimate-margin,estimate+margin; method='Student t interval'
            else:
                estimate=measure(values); lower,upper=bootstrap_interval(values,measure,generator); method=f'percentile bootstrap (n={RESAMPLES}, seed={SEED})'
            intervals.append({'group':code,'variable':'MOCATOTS' if variable == 'moca' else 'Volume (mm3)', 'n':len(values), 'estimate':'median' if variable == 'moca' else 'mean', 'value':estimate,'ci_lower':lower,'ci_upper':upper,'ci_width':upper-lower,'method':method})
    contrasts={}
    for first,label in [(1,'normal'),(3,'mci')]:
        for variable in ('moca','volume'):
            contrasts[f'{label}_vs_dementia_{variable}']=rank_comparison(groups[variable][first],groups[variable][4])
    sex_results, age_results, sensitivity = stratified_analyses(records)
    sampling, estimates = sampling_analysis(groups['volume'])
    result={'design':{'phase':3,'purpose':'hypothesis testing and confidence intervals','primary_comparisons':'4-group cognitive status differences','n':len(records),'alpha':.05,'multiple_comparison_correction':'Bonferroni for rank post-hoc tests; Tukey HSD for ANOVA','non_parametric_rationale':'MoCA is bounded and left-skewed; see Shapiro-Wilk results','seed':SEED,'bootstrap_resamples':RESAMPLES,'software':{'python':sys.version.split()[0],'scipy':scipy.__version__,'reportlab':reportlab.Version},'volume_definition':'mean of positive left and right volumes in mm3'}, 'normality_assessment':{'overall':overall,'volume_by_group':normality},'group_comparison_moca':comparisons['moca'],'group_comparison_volume':comparisons['volume'],'correlations':correlations,'confidence_intervals':intervals,'key_contrasts':contrasts,'stratified_analysis_sex':sex_results,'stratified_analysis_age':age_results,'sensitivity_volume_cutpoint':sensitivity}
    chart_box([(STATUS[code],groups['moca'][code]) for code in STATUS],'MOCATOTS by cognitive status',FIG/'moca_by_group_boxplot.svg','MOCATOTS score')
    chart_box([(STATUS[code],groups['volume'][code]) for code in STATUS],'Entorhinal volume by cognitive status',FIG/'volume_by_group_boxplot.svg','Bilateral mean volume (mm3)')
    scatter(records,FIG/'moca_volume_scatter_by_group.svg')
    result.update(cohort_audit=audit, sampling_distribution_volume_mean_difference=sampling,
                  phase2_prevalence_difference=prevalence_difference(sensitivity['contrasts'][1]),
                  sensitivity_fractional_moca=moca_sensitivity(records))
    sampling_figure(sampling, estimates, FIG/'volume_mean_difference_sampling.svg')
    (OUT/'phase3_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    build_report(result)
    shutil.copyfile(OUT/'report_phase3.pdf', ROOT/'reports'/'phase3.pdf')
    print(f"Phase 3: {len(records)} participants; results in {OUT}")


if __name__ == '__main__':
    main()
