"""Episode-independent segment review and an honest pre-intervention relabel queue."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from episode_io import journal_bytes, load_rows, hdf5_only


def review_document(episode):
    episode = Path(episode)
    target = episode/'correction_review.json'
    if target.is_file() and not hdf5_only(episode):
        return json.loads(target.read_text())
    if (episode/'data.hdf5').is_file():
        with h5py.File(episode/'data.hdf5', 'r') as data:
            if 'dagger/review_json' in data:
                return json.loads(data['dagger/review_json'][:].tobytes().decode('utf-8'))
    return None


def save_review(episode, document):
    episode = Path(episode)
    if hdf5_only(episode):
        payload = json.dumps(document, ensure_ascii=False, indent=2).encode('utf-8')
        with h5py.File(episode/'data.hdf5', 'a') as data:
            if 'dagger/review_json' in data:
                del data['dagger/review_json']
            data.create_dataset('dagger/review_json', data=np.frombuffer(payload,dtype=np.uint8), compression='gzip')
        return episode/'data.hdf5'
    target = episode/'correction_review.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(target)
    return target


def digest(episode):
    return hashlib.sha256(journal_bytes(episode)).hexdigest()


def context_frames(rows, start, seconds=1.):
    preceding = [row for row in rows if row['index'] < start]
    if not preceding or preceding[-1]['intervention']:
        return []
    # A pedal pause can take seconds. Anchor the window at the last MODEL
    # observation, rather than losing the useful context during the pause.
    last = preceding[-1]
    return [row['index'] for row in preceding if not row['intervention']
            and row['generation'] == last['generation']
            and 0 <= last['timestamp'] - row['timestamp'] <= seconds]


def create_review(episode, context_seconds=1.):
    from export_corrections import correction_segments
    target = episode / 'correction_review.json'
    if review_document(episode) is not None:
        load_review(episode)  # Do not overwrite decisions or silently reuse stale ones.
        return episode/'data.hdf5' if hdf5_only(episode) else target
    rows = load_rows(episode)
    segments = []
    for part in correction_segments(rows, .1):
        start, end = part[0]['index'], part[-1]['index']
        context = context_frames(rows, start, context_seconds)
        segments.append({'start': start, 'end': end, 'generation': part[0]['generation'],
                         'decision': 'pending', 'reason': '',
                         'pre_intervention_unlabeled_frames': context,
                         'context_status': 'needs_expert_relabel' if context else 'no_model_context'})
    document = {'schema': 'dagger_segment_review_v1', 'frames_sha256': digest(episode),
                'segments': segments,
                'note': 'Inclusive frame ranges. Review handover transients and tracking. '
                        'Context model actions are NOT expert labels; collect a recovery '
                        'demonstration at these states or obtain explicit expert labels.'}
    return save_review(episode, document)


def load_review(episode):
    review = review_document(episode)
    if review is None:
        return None
    if review.get('schema') != 'dagger_segment_review_v1' or review.get('frames_sha256') != digest(episode):
        raise ValueError(f'Stale or invalid correction review: {episode}')
    occupied = set()
    for part in review['segments']:
        if (type(part['start']) is not int or type(part['end']) is not int
                or part['start'] < 0 or part['end'] < part['start']
                or part['decision'] not in ('pending', 'accept', 'reject')):
            raise ValueError('Invalid review range or decision')
        indices = set(range(part['start'], part['end'] + 1))
        if occupied & indices:
            raise ValueError('Overlapping correction review ranges')
        occupied.update(indices)
    return review


def reviewed_rows(episode, rows):
    review = load_review(episode)
    if review is None:
        return [], 'missing segment review'
    accepted = {i: part['generation'] for part in review['segments'] if part['decision'] == 'accept'
                for i in range(part['start'], part['end'] + 1)}
    selected = []
    for row in rows:
        if row['index'] in accepted:
            if not row['intervention'] or row['generation'] != accepted[row['index']]:
                raise ValueError('Review range includes a model frame or another handover')
            selected.append(row)
    if set(accepted) != {r['index'] for r in selected}:
        raise ValueError('Review range references missing frames')
    return selected, 'no accepted correction segments' if not selected else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--segment', type=int, help='zero-based segment number')
    parser.add_argument('--decision', choices=['accept', 'reject', 'pending'])
    parser.add_argument('--reason', default='')
    args = parser.parse_args()
    path = create_review(args.episode)
    if (args.segment is None) != (args.decision is None):
        parser.error('--segment and --decision must be supplied together')
    if args.segment is not None:
        review = load_review(args.episode)
        if not 0 <= args.segment < len(review['segments']):
            parser.error('segment index out of bounds')
        review['segments'][args.segment].update(decision=args.decision, reason=args.reason)
        save_review(args.episode, review)
    print(path)
    print(json.dumps(load_review(args.episode), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
