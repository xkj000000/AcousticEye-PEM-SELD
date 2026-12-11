"""Read the diagnosis windows associated with a recording's capture clock."""
import json
import math
from pathlib import Path

from joint_tracking import DirectionTracker
from scene_status import detection_result

WINDOW_LIMIT = 240
RECORD_LIMIT = 65536


def read_record(path):
    try:
        with path.open(encoding='utf-8') as handle:
            content = handle.read(RECORD_LIMIT + 1)
        if len(content) <= RECORD_LIMIT:
            record = json.loads(content)
            if isinstance(record, dict):
                return record
    except (OSError, ValueError):
        pass
    return {}


def session_path(root, identifier):
    candidate = (root / identifier).resolve()
    recordings = (root / 'recordings').resolve()
    if not candidate.is_relative_to(recordings):
        raise ValueError('录音场次路径无效')
    parts = candidate.relative_to(recordings).parts
    if not ((len(parts) == 2 and parts[0] in ('managed', 'replays')) or
            (len(parts) == 3 and parts[0] == 'replays' and parts[1].startswith('web-')) or
            (len(parts) == 4 and parts[0] == 'replays' and parts[1].startswith('web-') and parts[2]=='managed')):
        raise ValueError('请选择有效的录音场次')
    if not candidate.is_dir():
        raise ValueError('录音场次已不存在')
    return candidate


def default_thresholds(root):
    path = root.parent / 'fault_diagnosis_system/checkpoints/multilabel_results_delta.json'
    with path.open(encoding='utf-8') as handle:
        profile = json.load(handle)['AirCompressor']
    return dict(model='AirCompressor / Ensemble', rules=[
        dict(label=label, threshold=threshold)
        for label, threshold in zip(profile['class_names'],profile['Ensemble']['thresholds'],strict=True)])


def replay_sessions(root):
    replays = root / 'recordings/replays'
    if not replays.is_dir():
        return []
    sessions = []
    for path in replays.iterdir():
        if path.is_dir():
            if path.name.startswith('web-'):
                sessions.extend(path.iterdir())
                managed=path/'managed'
                if managed.is_dir():sessions.extend(managed.iterdir())
            else:sessions.append(path)
    return [p for p in sessions if p.is_dir() and p.resolve().is_relative_to(replays.resolve())
            and (p / 'handoff/session.json').is_file()]


def _number(value):
    if type(value) in (int, float) and abs(value) <= 1e18 and math.isfinite(value):
        return value
    return None


def _audits(handoff, known):
    reasons = {}
    for path in sorted(handoff.glob('pipeline_events*.jsonl'), reverse=True)[:4]:
        try:
            with path.open('rb') as handle:
                size = path.stat().st_size
                if size > 2**20:
                    handle.seek(size - 2**20)
                    handle.readline()
                lines = handle.read(2**20).splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if (isinstance(item, dict) and item.get('event') == 'model_result'
                    and isinstance(item.get('segment_id'), str) and item['segment_id'] in known):
                reasons[item['segment_id']] = item.get('reason')
    return reasons


def _model_judgment(result, request):
    """Read model threshold evidence separately from the field verdict."""
    details = result.get('model_details')
    details = details if isinstance(details, dict) else {}
    classes = details.get('classes')
    scores = []
    rule = 'reference_match' if details.get('reference_match') is True else None
    if isinstance(classes, dict) and classes:
        rule = 'class_thresholds'
        for name, row in list(classes.items())[:32]:
            if not isinstance(row, dict):
                continue
            peak, cutoff = _number(row.get('peak')), _number(row.get('threshold'))
            if peak is None or cutoff is None or not 0 <= peak <= 1 or not 0 <= cutoff <= 1:
                continue
            hits = row.get('hits')
            crossed = hits > 0 if type(hits) is int and hits >= 0 else peak >= cutoff
            scores.append(dict(label=name[:100], score=peak, threshold=cutoff, crossed=crossed))

    robust_scores = details.get('scores')
    if rule is None and isinstance(robust_scores, dict) and details.get('decision') in ('candidate', 'abstained', 'background'):
        rule = 'robust_score_margin'

    judgment = None
    model_label = None
    candidate = details.get('public_model_candidate')
    candidate = candidate if isinstance(candidate, dict) else result
    active = _number(request.get('active_fraction', 1))
    ready = _number(request.get('separation_ready_fraction', 1))
    valid_audio = (not request.get('missing_samples', 0) and active is not None
                   and active > 0 and ready is not None and ready >= 1)
    if valid_audio and not result.get('test_result'):
        if rule == 'reference_match':
            judgment, model_label = 'fault', 'Bearing'
        elif rule == 'class_thresholds' and scores:
            crossed = [row['label'] for row in scores if row['crossed']]
            if crossed:
                judgment, model_label = 'fault', ','.join(crossed)
            elif len(scores) == len(classes):
                judgment, model_label = 'normal', 'normal'
        elif rule == 'robust_score_margin' and details['decision'] == 'background':
            judgment, model_label = 'background', 'background'
        elif rule == 'robust_score_margin' and details['decision'] == 'candidate':
            model_label = candidate.get('label')
            if isinstance(model_label, str) and model_label not in ('', 'unknown'):
                judgment = 'normal' if model_label == 'normal' else 'fault'
    if result and (not valid_audio or result.get('test_result')):
        judgment = 'unknown'
    elif rule and judgment is None:
        judgment = 'unknown'
    scored = sorted(scores,key=lambda row:(row['crossed'],row['score']),reverse=True)
    return dict(model_rule=rule, model_judgment=judgment, model_label=model_label,
                classifier=candidate.get('model_name'), classifier_score=_number(candidate.get('score')),
                minimum_score=_number(details.get('minimum_score')),
                minimum_margin=_number(details.get('minimum_margin')),
                score_margin=_number(details.get('score_margin')), scores=scored)


def diagnosis_windows(root, identifier):
    folder = session_path(root, identifier)
    handoff = (folder / 'handoff').resolve()
    if handoff.parent != folder:
        raise ValueError('诊断记录路径无效')
    session = read_record(handoff / 'session.json')
    status = read_record(handoff / 'status.json')
    manifest = read_record(folder / 'processing_manifest.json')
    start = _number(manifest.get('capture_start_sample')) or 0
    requests = {}
    for group in ('requests', 'expired', 'processed_requests'):
        parent = (handoff / group).resolve()
        if parent.parent != handoff:
            continue
        for path in parent.glob('*.json'):
            stamp = path.stem.rsplit('_', 2)
            source = stamp[-2][1:] if len(stamp) == 3 and stamp[-2].startswith('s') else '0'
            sequence = stamp[-1]
            if (len(source) <= 6 and len(sequence) <= 12 and source.isascii() and source.isdigit()
                    and sequence.isascii() and sequence.isdigit()):
                try:
                    modified = path.stat().st_mtime_ns
                except OSError:
                    continue
                requests[path.stem] = (modified, int(sequence), int(source), group, path)
    records = []
    for segment_id, (_, _, _, group, path) in sorted(requests.items(), key=lambda pair:pair[1][:3], reverse=True)[:WINDOW_LIMIT]:
        request = read_record(path)
        source = request.get('source_id')
        begin, end = _number(request.get('start_sample')), _number(request.get('end_sample'))
        rate = _number(request.get('capture_sample_rate', 48000))
        if (type(source) is int and source > 0 and rate and rate > 0
                and begin is not None and end is not None and start <= begin < end
                and request.get('session_id') == session.get('session_id')
                and request.get('segment_id') == segment_id):
            records.append((segment_id, source, group, request, begin, end, rate))

    audits = _audits(handoff, {row[0] for row in records})
    output = []
    history = DirectionTracker()
    for segment_id, source, group, request, begin, end, rate in sorted(records,key=lambda row:(row[4],row[5])):
        result = read_record(handoff / 'processed' / (segment_id + '.json'))
        if not result:
            result = read_record(handoff / 'results' / (segment_id + '.json'))
        if (result.get('session_id') != session.get('session_id') or result.get('source_id') != source
                or result.get('segment_id') != segment_id):
            result = {}
        reason = audits.get(segment_id)
        if group == 'expired':
            state, reason = 'unavailable', 'model_timeout'
        elif result:
            if result.get('review_only') or result.get('test_result') or reason or segment_id not in audits:
                state = 'review'
            else:
                state = 'fault' if result.get('is_fault') else 'normal'
        elif status.get('detector_state') == 'session_closed':
            state, reason = 'unavailable', 'result_missing'
        else:
            state = 'pending'
        path = (handoff / 'audio' / (segment_id + '.wav')).resolve()
        audio = path.relative_to(root).as_posix() if path.parent == handoff / 'audio' and path.is_file() else None

        if request.get('model_input') == 'raw_four_joint' and result and state not in ('pending','unavailable'):
            details = result.get('model_details')
            joint = details.get('joint_events', ()) if isinstance(details,dict) else ()
            joint = [dict(row) for row in joint if isinstance(row,dict) and type(row.get('angle')) is int and
                     0<=row['angle']<360] if isinstance(joint,list) else []
            if joint and not any('track_id' in row for row in joint):
                history.update(joint, round(end))
            for event in joint:
                model_details = event.get('details')
                if not isinstance(model_details,dict):
                    model_details = {}
                synthetic = dict(label=event.get('label'), model_name=event.get('classifier'), score=event.get('score'),
                                 model_details=model_details)
                valid = event.get('location_valid') is True
                verified = event.get('verified') is True and reason is None and segment_id in audits
                joint_state = ('fault' if event.get('is_fault') else 'normal') if verified else 'review'
                why = ('joint_direction_pending' if not event.get('direction_confirmed',True) else
                       'joint_direction_ambiguous' if not valid else reason)
                if event.get('label')=='background':
                    why = event.get('details', {}).get('background_gate') or why
                if why is None and not verified and event.get('is_fault'):
                    why = 'joint_review_only'
                if why == 'joint_review_only' and event.get('site_status')=='no_site_calibration':
                    why = 'joint_no_site_calibration'
                output.append(dict(id=f"{segment_id}@{event['angle']}", source=event.get('track_id',event['angle']//10+1),
                    start=(begin-start)/rate,end=(end-start)/rate,angle=event['angle'] if valid else None,
                    candidate_angle=event['angle'], joint=True, reference=bool(model_details.get('reference_match')),
                    state=joint_state, reason=why, classifier_votes=model_details.get('classifier_votes'),
                    uncertainty_reason=model_details.get('uncertainty_reason'),industrial_support=model_details.get('industrial_support'),
                    label=event.get('label'),score=_number(event.get('score')),model=event.get('classifier'),
                    **_model_judgment(synthetic,request),active=_number(request.get('active_fraction')),
                    missing=_number(request.get('missing_samples')),level=_number(request.get('output_dbfs')),audio=audio))
            if joint:
                continue
            scene=detection_result(result,request,reason)
            if scene.get('state') in ('fault','normal'):
                state='review' if scene['state']=='fault' else 'normal'
                reason='joint_direction_pending' if state=='review' else None
                view=_model_judgment({},request)
                view.update(model_judgment=scene['state'],model_label=scene.get('label'),
                            model_rule='reference_absence' if scene.get('scope')=='bearing_reference' and state=='normal' else 'scene_detection')
                output.append(dict(id=segment_id,source=source,start=(begin-start)/rate,end=(end-start)/rate,
                    joint=True,reference=scene.get('scope')=='bearing_reference',angle=None,
                    state=state,reason=reason,label=scene.get('label'),score=_number(result.get('score')),
                    model=result.get('model_name'),**view,level=_number(request.get('output_dbfs')),
                    active=_number(request.get('active_fraction')),missing=_number(request.get('missing_samples')),audio=audio))
                continue
            state,reason = 'unavailable','joint_no_spatial_evidence'

        model = _model_judgment(result, request) if state not in ('unavailable', 'pending') else _model_judgment({}, request)
        output.append(dict(id=segment_id, source=source, start=(begin-start)/rate, end=(end-start)/rate,
            joint=request.get('model_input')=='raw_four_joint',
            angle=_number(request.get('direction_deg')) if request.get('direction_valid') is True else None,
            state=state, reason=reason, label=result.get('label'), score=_number(result.get('score')),
            model=result.get('model_name'), **model,
            level=_number(request.get('output_dbfs')), active=_number(request.get('active_fraction')),
            missing=_number(request.get('missing_samples')), audio=audio))
    output.sort(key=lambda row:(row['start'],row['source']))
    return dict(session=identifier, rows=output, limit=WINDOW_LIMIT, truncated=len(requests)>WINDOW_LIMIT,
                input=session.get('model_input'), detector_state=status.get('detector_state'),
                dropped=_number(status.get('dropped_windows')), led=status.get('board_led'))
