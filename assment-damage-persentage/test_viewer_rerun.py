"""Browser regression for a saved assessment. All requests stay in the browser fixture."""
from pathlib import Path
from urllib.parse import urlparse

import pytest


def test_run_again_after_response():
    browser_api = pytest.importorskip('playwright.sync_api')
    photo = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=='
    item = dict(id='test', name='sample.jpg', day='2026/12/29', status='Ready')
    row = dict(id='P1', label='hood', findings={'F1': 'dent'})
    data = dict(full_area_percent=20, targets=[row], automatic=[], unresolved=[])
    preview = dict(status='Ready', data=data, images=[photo], frame=[1, 1],
                   masks={}, panels={}, token='test', report=None)
    calls = []

    def reply(route):
        path = urlparse(route.request.url).path
        if path == '/':
            return route.fulfill(path=Path(__file__).with_name('viewer.html'), content_type='text/html')
        if path == '/inspections':
            return route.fulfill(json=[item])
        if path == '/preview/test':
            return route.fulfill(json=preview)
        if path != '/assess/test':
            return route.abort()
        calls.append(route.request.post_data_json)
        if len(calls) == 2:
            return route.fulfill(status=502, json={'detail': 'TokenLimit during check response.'})
        report = dict(recommendations=[row])
        if len(calls) == 1:
            report['fallback'] = 'token_limit'
        preview.update(status='Saved', report=report)
        return route.fulfill(json=report)

    with browser_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(service_workers='block')
        page.set_default_timeout(4000)
        page.route('**/*', reply)
        page.on('dialog', lambda dialog: dialog.accept())
        page.goto('http://127.0.0.1/')
        run = page.locator('#run')
        for expected in (False, True, True):
            with page.expect_response('**/assess/test'):
                run.click()
            browser_api.expect(run).to_have_text('Run again')
            browser_api.expect(run).to_be_enabled()
            assert calls[-1]['retry'] is expected
        assert len(calls) == 3
        browser.close()
