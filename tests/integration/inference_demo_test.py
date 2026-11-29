"""Run the real executable and verify that mock boxes/points match rendered PNG pixels."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
executable = Path(sys.argv[1]).resolve()
build = root / 'build'
build.mkdir(exist_ok=True)
sys.path.insert(0, str(root / 'tools'))
from png_checks import read_png as checked_png


def check(condition, message='inference demo check failed'):
    if not condition:
        raise AssertionError(message)


def read_png(path):
    width, height, channels, raw = checked_png(path)
    stride = width * channels
    check(len(raw) == (stride + 1) * height)
    rows = []
    previous = bytearray(stride)
    for y in range(height):
        mode = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        check(mode <= 4)
        for x in range(stride):
            a = row[x - channels] if x >= channels else 0
            b = previous[x]
            c = previous[x - channels] if x >= channels else 0
            if mode == 1:
                predictor = a
            elif mode == 2:
                predictor = b
            elif mode == 3:
                predictor = (a + b) // 2
            elif mode == 4:
                p = a + b - c
                distances = abs(p-a), abs(p-b), abs(p-c)
                predictor = a if distances[0] <= distances[1] and distances[0] <= distances[2] else (
                    b if distances[1] <= distances[2] else c)
            else:
                predictor = 0
            row[x] = (row[x] + predictor) & 255
        rows.append(row)
        previous = row
    return width, height, channels, rows


def run(directory, style):
    subprocess.run([str(executable), '--inference-demo', '--roi-width', '160', '--roi-height', '96',
        '--input-width', '80', '--input-height', '80', '--demo-frames', '3', '--mock-seed', '42',
        '--overlay-style', style, '--output', str(directory)], cwd=root, check=True, capture_output=True,
        timeout=15)
    sessions = list(directory.glob('inference_demo_*'))
    check(len(sessions) == 1)
    session = sessions[0]
    metadata = json.loads((session / 'demo.json').read_text(encoding='utf-8'))
    check(metadata['input_shape'] == [1, 3, 80, 80] and metadata['backend'] == 'mock')
    check(metadata['classes'] == ['object'] and metadata['seed'] == 42)
    check(metadata['nms_coordinate_space'] == 'input_pixels_before_clip' and not metadata['output_has_nms'])
    check(metadata['confidence_threshold'] == 0.25 and metadata['nms_iou'] == 0.45)
    records = [json.loads(line) for line in (session / 'detections.jsonl').read_text(encoding='utf-8').splitlines()]
    check(len(records) == 3 and len(list((session / 'images').glob('*.png'))) == 3)
    boxes = []
    for ident, record in enumerate(records, 1):
        check(record['frame_id'] == ident and record['completed_ms'] >= record['captured_ms'])
        check(len(record['detections']) == 1)
        box = record['detections'][0]['box']
        check(0 <= box['left'] < box['right'] <= 160 and 0 <= box['top'] < box['bottom'] <= 96)
        boxes.append(box)
        width, height, channels, rows = read_png(session / record['path'])
        check((width, height) == (160, 96))
        left, top = math.floor(box['left']), math.floor(box['top'])
        right, bottom = math.ceil(box['right']), math.ceil(box['bottom'])
        cx, cy = left + (right-left)//2, top + (bottom-top)//2
        expected = set()
        for y in range(height):
            for x in range(width):
                inside = left <= x < right and top <= y < bottom
                painted = (inside and (x < left+2 or x >= right-2 or y < top+2 or y >= bottom-2)) if style == 'box' else (
                    (x-cx)**2 + (y-cy)**2 <= 9)
                if painted:
                    expected.add((x, y))
        actual = {(x, y) for y, row in enumerate(rows) for x in range(width)
                  if row[x*channels:x*channels+3] == bytes((0,255,0))}
        check(actual == expected and actual, f'{style} PNG pixels must agree with manifest coordinates')
    check(boxes[0] != boxes[1] != boxes[2], 'the mock must move the box on successive frames')


with tempfile.TemporaryDirectory(prefix='inference-demo-test-', dir=build) as temp:
    directory = Path(temp).resolve()
    check(directory.is_relative_to(build.resolve()))
    run(directory / 'box', 'box')
    run(directory / 'point', 'point')
    session, = (directory / 'box').glob('inference_demo_*')
    reference = [json.loads(line) for line in (session / 'detections.jsonl').read_text().splitlines()]
    manifest = session / 'frames.jsonl'
    manifest.write_text('\n'.join(json.dumps({'frame_id': ident, 'path': record['path']})
        for ident, record in zip([10, 4, 95], reference)), encoding='utf-8')
    for mode, source, ids in [('--image', session / reference[0]['path'], [1]),
                              ('--replay', session, [10, 4, 95])]:
        output = directory / mode[2:]
        subprocess.run([str(executable), mode, str(source), '--output', str(output),
                        '--input-width', '80', '--input-height', '80'], check=True, timeout=15)
        results, = output.glob('offline_*/detections.jsonl')
        rows = [json.loads(line) for line in results.read_text(encoding='utf-8').splitlines()]
        check([row['frame_id'] for row in rows] == ids)
        for expected, row in zip(reference, rows):
            check(row['detections'] == expected['detections'] and row['backend'] == 'mock')
            check(row['processing_ms'] >= row['pipeline_ms'] >= 0)
    with manifest.open('a', encoding='utf-8') as stream:
        stream.write('\n{"frame_id":8,"path":"../missing.png"}')
    output = directory / 'failed'
    failed = subprocess.run([str(executable), '--replay', str(session), '--output', str(output)],
                            capture_output=True, timeout=15)
    check(failed.returncode == 1 and b'frames.jsonl:4' in failed.stdout + failed.stderr)
    check(not list(output.rglob('detections.jsonl')))

    # Regression: malformed JSON and non-PNG input must exit cleanly with code 1 (never std::terminate).
    bad_json_session = directory / 'bad_json_session'
    bad_json_session.mkdir()
    (bad_json_session / 'frames.jsonl').write_text('{"frame_id": 1, broken\n', encoding='utf-8')
    bad_json = subprocess.run([str(executable), '--replay', str(bad_json_session), '--output', str(directory / 'bad_json_out')],
                              capture_output=True, timeout=15)
    check(bad_json.returncode == 1 and b'frames.jsonl:1' in bad_json.stdout + bad_json.stderr,
          f'malformed JSON must report line error cleanly, got rc={bad_json.returncode}')

    corrupt_png = directory / 'corrupt.png'
    corrupt_png.write_bytes(b'not a valid png file')
    bad_img = subprocess.run([str(executable), '--image', str(corrupt_png), '--output', str(directory / 'bad_img_out')],
                             capture_output=True, timeout=15)
    check(bad_img.returncode == 1, f'corrupt PNG must exit cleanly with code 1, got rc={bad_img.returncode}')
print('Real mock inference PNGs match box/point coordinates')
