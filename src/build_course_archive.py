"""Assemble a coursework ZIP without participant identifiers or input CSVs."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def build_archive(destination, phases):
    reports = ROOT / 'reports'
    files = [ROOT / name for name in ('README.md', 'PROJECT_CARD.md', 'COURSE_CHECKLIST.md',
                                     'requirements.txt', 'data/README.md')]
    files.extend((ROOT / 'src').glob('*.py'))
    files.extend(path for path in (ROOT / 'src' / 'assets').rglob('*')
                 if path.is_file() and not path.name.startswith('.'))
    if 2 in phases:
        files.append(reports / 'phase2.tex')
    for index in phases:
        files.append(reports / f'phase{index}.pdf')
        files.extend((ROOT / 'notebooks').glob(f'phase{index}_*.ipynb'))
        files.extend(path for path in (reports / f'phase{index}').glob('*') if path.suffix in ('.json', '.csv'))
        files.extend(path for path in (ROOT / 'figures' / f'phase{index}').glob('*') if path.suffix in ('.svg', '.pdf'))
    missing = [path.relative_to(ROOT) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Regenerate missing reports before packaging: {missing}')
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            payload = path.read_bytes()
            if name == 'reports/phase4/phase4_results.json':
                result = json.loads(path.read_text(encoding='utf-8'))
                for row in result['regression']['influence']:
                    del row['naccid']
                payload = (json.dumps(result, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload)
    print(destination)


def main():
    reports = ROOT / 'reports'
    for phase in range(1, 5):
        build_archive(reports / f'phase{phase}' / f'phase{phase}_submission.zip', (phase,))
    build_archive(reports / 'phases_1_to_4_submission.zip', (1, 2, 3, 4))


if __name__ == '__main__':
    main()
