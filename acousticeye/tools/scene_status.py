"""Current fault presence, separate from direction and historical windows."""
import math
import time


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def detection_result(result, request, reason=None, *, now=None):
    details = result.get('model_details')
    details = details if isinstance(details, dict) else {}
    scene = details.get('scene')
    scene = scene if isinstance(scene, dict) else {}
    state = scene.get('state', 'uncertain')
    if state not in ('fault', 'normal', 'uncertain'):
        state = 'uncertain'
    unsafe = result.get('test_result') or request.get('missing_samples', 0) or reason in (
        'joint_result_stale', 'result_expired', 'model_timeout', 'out_of_order', 'audio_gap')
    if unsafe:
        state = 'uncertain'
    directions = []
    faults = []
    for event in details.get('joint_events', []):
        if isinstance(event, dict) and event.get('is_fault') and state=='fault':
            label=event.get('label') or 'unknown'
            localized=event.get('location_valid') and event.get('verified') and _finite(event.get('angle'))
            faults.append(dict(label=label,angle=event['angle'] if localized else None,
                               track_id=event.get('track_id'),angular_velocity_deg_s=event.get('angular_velocity_deg_s'),
                               direction_sample=event.get('direction_sample'),prediction_seconds=event.get('direction_prediction_seconds')))
        if (isinstance(event, dict) and event.get('is_fault') and event.get('location_valid')
                and event.get('verified') and _finite(event.get('angle')) and not unsafe):
            directions.append(dict(angle=event['angle'], label=event.get('label', 'unknown'),
                                   track_id=event.get('track_id'),angular_velocity_deg_s=event.get('angular_velocity_deg_s'),
                                   direction_sample=event.get('direction_sample'),prediction_seconds=event.get('direction_prediction_seconds')))
    if state=='fault' and not faults:
        faults.append(dict(label=scene.get('label',result.get('label')) or 'unknown',angle=None,track_id=None))
    return dict(state=state, scope=scene.get('scope', 'model'),
                label=scene.get('label', result.get('label', 'unknown')), directions=directions, faults=faults,
                direction_state='located' if directions else 'pending' if state == 'fault' else 'none',
                end_sample=request['end_sample'], session_id=request['session_id'],
                updated_at=time.time() if now is None else now,
                reason='invalid_or_stale_audio' if unsafe else scene.get('reason'),
                seconds=details.get('seconds'))


def live_detection(status, preview, *, now=None):
    """Expired, stopped, or broken capture is never a green normal result."""
    now = time.time() if now is None else now
    detection = status.get('last_detection')
    if preview.get('state') == 'closed' or status.get('detector_state') == 'session_closed':
        return dict(state='stopped', directions=[])
    if status.get('worker_error') or preview.get('error'):
        return dict(state='unavailable', reason='processing_error', directions=[])
    if not isinstance(detection, dict):
        return dict(state='waiting', directions=[])
    result = dict(detection)
    stamp = result.get('updated_at')
    age = max(0., now-stamp) if _finite(stamp) else None
    received = preview.get('received_sample')
    if not _finite(received):
        received = preview.get('files', {}).get('raw_preview.wav', {}).get('end_sample')
    end = result.get('end_sample')
    lag = max(0., (received-end)/48000) if _finite(received) and _finite(end) else None
    result.update(age_seconds=round(age, 3) if age is not None else None,
                  lag_seconds=round(lag, 3) if lag is not None else None)
    if (age is None or age > 1.5 or stamp > now+1 or lag is not None and lag > 1.5
            or preview.get('live') is False):
        result.update(state='unavailable', reason='stale_detection', directions=[], faults=[])
    return result
