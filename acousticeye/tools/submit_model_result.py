"""Adapter for the real model; CLI writes explicitly marked integration tests."""
import argparse
import json
import math
from pathlib import Path

from fault_pipeline import atomic_json


def submit_result(request_path, *, is_fault, label, score, model_name, test_result=False,
                  details=None, review_only=False):
    request_path = Path(request_path)
    request = json.loads(request_path.read_text(encoding='utf-8'))
    if type(is_fault) is not bool or not math.isfinite(score):
        raise ValueError('require boolean decision and finite score')
    result = dict(protocol='acousticeye.result.v1', session_id=request['session_id'],
                  source_id=request['source_id'], segment_id=request['segment_id'],
                  is_fault=is_fault, label=label, score=score, model_name=model_name,
                  test_result=test_result)
    if details is not None:
        result['model_details'] = details
    if review_only:
        result['review_only'] = True
    destination = request_path.parent.parent/'results'/(request['segment_id']+'.json')
    atomic_json(destination, result)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--decision', choices=('fault', 'normal'), required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--score', type=float, required=True)
    parser.add_argument('--manual-test', action='store_true', required=True,
                        help='必填：此命令仅构造接口测试结果，不执行故障识别')
    args = parser.parse_args()
    path = submit_result(args.request, is_fault=args.decision=='fault', label=args.label,
                         score=args.score, model_name='manual_integration_test', test_result=True)
    print('Wrote MANUAL TEST result (production sessions reject it):', path)


if __name__ == '__main__':
    main()
