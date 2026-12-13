"""Archive stopped experiments and verify every ZIP member before relocation."""
import hashlib
import json
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
stage = ROOT / 'exports'
stage.mkdir(exist_ok=True)
archive = stage / f'UAV_training_results_{stamp}.zip'
if archive.exists():
    raise RuntimeError('Archive already exists')
move = [ROOT / 'outputs/uav92', ROOT / 'outputs/uav400']
move += sorted(p for p in (ROOT / 'work').iterdir()
               if p.is_dir() and p.name.startswith(('uav92', 'uav400')))
move += [ROOT / 'work/stop-before-export.log']
copy = [ROOT / p for p in ('uav92', 'tools', '.run', 'reports',
                           'work/task_reports', 'README.md', '任务报告.md')]
inputs = []
for role, paths, prefix in [('move', move, 'results'), ('copy', copy, 'project_snapshot')]:
    for path in paths:
        if not path.exists():
            continue
        files = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
        for file in files:
            relative = file.relative_to(ROOT)
            if '__pycache__' in relative.parts or file.suffix == '.pyc':
                continue
            inputs.append((role, file, f'{prefix}/{relative.as_posix()}'))
manifest = dict(created=datetime.now().isoformat(), root=str(ROOT),
                remove_after_desktop_verification=[str(p.relative_to(ROOT)) for p in move if p.exists()],
                files=[])
total = sum(p.stat().st_size for _, p, _ in inputs)
print(f'INPUT {len(inputs)} files; {total / 1024**3:.2f} GiB; archive {archive}', flush=True)
processed = 0
last = time.monotonic()
with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED,
                     compresslevel=1, allowZip64=True) as output:
    for index, (role, source, member) in enumerate(inputs, 1):
        before = source.stat()
        digest = hashlib.sha256()
        with source.open('rb') as stream, output.open(member, 'w', force_zip64=True) as target:
            while chunk := stream.read(4 * 1024 * 1024):
                digest.update(chunk)
                target.write(chunk)
                processed += len(chunk)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source changed during archival: {source}')
        manifest['files'].append(dict(role=role, source=str(source.relative_to(ROOT)),
                                      member=member, bytes=before.st_size,
                                      sha256=digest.hexdigest()))
        if time.monotonic() - last >= 10:
            print(f'PACK {index}/{len(inputs)}; {processed / 1024**3:.2f}/{total / 1024**3:.2f} GiB', flush=True)
            last = time.monotonic()
    output.writestr('MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    output.writestr('README.txt', '训练已停止。results内为训练结果、模型和日志；project_snapshot内为代码、配置与报告快照。\n旧大地图结果在results/outputs/uav92，小地图结果在results/outputs/uav400。\n每个源文件的字节数与SHA256见MANIFEST.json。代码原件保留在原项目。\n')
print('VERIFY reading every archive member and checking SHA256', flush=True)
with zipfile.ZipFile(archive) as check:
    for index, row in enumerate(manifest['files'], 1):
        digest = hashlib.sha256()
        with check.open(row['member']) as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != row['sha256']:
            raise RuntimeError(f'ZIP verification failed: {row["member"]}')
        if index % 2000 == 0:
            print(f'VERIFY {index}/{len(manifest["files"])}', flush=True)
manifest['archive'] = str(archive)
manifest['archive_bytes'] = archive.stat().st_size
digest = hashlib.sha256()
with archive.open('rb') as stream:
    while chunk := stream.read(4 * 1024 * 1024):
        digest.update(chunk)
manifest['archive_sha256'] = digest.hexdigest()
audit = ROOT / 'reports' / f'training-export-{stamp}.json'
audit.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
(stage / 'latest-export.json').write_text(json.dumps(dict(archive=str(archive), audit=str(audit),
    sha256=manifest['archive_sha256']), indent=2), encoding='utf8')
print(json.dumps(dict(archive=str(archive), audit=str(audit), bytes=manifest['archive_bytes'],
                     verified_files=len(manifest['files']), sha256=manifest['archive_sha256'])), flush=True)
