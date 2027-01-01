"""Assemble a coursework ZIP without participant identifiers or input CSVs."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    destination = ROOT / 'reports' / 'phases_1_to_4_submission.zip'
    reports = ROOT / 'reports'
    files = [ROOT / name for name in ('README.md', 'PROJECT_CARD.md', 'COURSE_CHECKLIST.md',
                                     'requirements.txt', 'data/README.md')]
    files.extend((ROOT / 'src').glob('*.py'))
    files.extend(path for path in (ROOT / 'src' / 'assets').rglob('*')
                 if path.is_file() and not path.name.startswith('.'))
    files.extend((ROOT / 'notebooks').glob('phase[1-4]_*.ipynb'))
    files.append(reports / 'phase2.tex')
    for index in range(1, 5):
        files.append(reports / f'phase{index}.pdf')
        files.extend(path for path in (reports / f'phase{index}').glob('*') if path.suffix in ('.json', '.csv'))
        files.extend(path for path in (ROOT / 'figures' / f'phase{index}').glob('*') if path.suffix in ('.svg', '.pdf'))
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            if name == 'reports/phase4/phase4_results.json':
                result = json.loads(path.read_text(encoding='utf-8'))
                for row in result['regression']['influence']:
                    del row['naccid']
                archive.writestr(name, json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            else:
                archive.write(path, name)
    print(destination)


if __name__ == '__main__':
    main()
