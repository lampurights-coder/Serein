import re, time
from playwright.sync_api import sync_playwright
from rules import host,matches,amount

def extract(site,title,text,price):
    text=' '.join(text.split())
    if not title or title not in text:return None,'Title unverified'
    after=text.split(title,1)[1][:240]
    if any(t in after for t in ('ناموجود','اتمام موجودی','آخرین قیمت فروخته','نیازمند استعلام','فعلا موجود نیست','توقف فروش')):return None,'Unavailable or historical'
    if site=='torob.com':
        m=re.search(r'([0-9۰-۹٠-٩,.٬٫]+)\s*(تومان|ریال)',after)
        if not m or any(x in after[:m.start()] for x in ('ارسال','قسط','آگهی','تخفیف','مدل دیگر','کرایه','ناموجود','هزینه')) or after[m.end():].startswith('ی'):
            return None,'Unverified amount'
        return amount(m[0]),'Advertised offer'
    if price and amount(price):return amount(price),'Listed price'
    m=re.match(r'^\s*((?:تومان|ریال)\s*[\d,.٬٫]+|[\d,.٬٫]+\s*(?:تومان|ریال))(?=\s|$)',after)
    return (amount(m[1]) if m else None),'Listed price'

def visit(urls,car,part):
    from urllib.parse import urlsplit
    out=[]
    if not urls:return out
    with sync_playwright() as p:
        b=p.chromium.launch(chromium_sandbox=True,timeout=10000)
        for url in urls:
            site=host(url)
            if not site:continue
            page=b.new_page(java_script_enabled=False,service_workers='block',accept_downloads=False)
            try:
                # Only one merchant document. No scripts, remote assets or cross-origin redirects.
                page.route('**/*',lambda route:route.continue_() if route.request.resource_type=='document' and host(route.request.url)==site and not route.request.redirected_from else route.abort())
                resp=page.goto(url,wait_until='domcontentloaded',timeout=13000)
                if not resp or resp.status!=200 or host(page.url)!=site:continue
                headings=page.locator('h1').all_text_contents()
                if not headings:continue
                title=' '.join(headings[0].split())
                if not matches(title,car,part):continue
                text=page.locator('body').inner_text(timeout=1400)
                price=page.locator('div.summary.entry-summary > p.price ins bdi,div.summary.entry-summary > p.price > .amount bdi').all_text_contents()
                val,kind=extract(site,title,text,price[0] if len(price)==1 else '')
                out.append(dict(site=site,url=url,title=title[:130],toman=val,kind=kind))
            except Exception:pass
            finally:page.close()
        b.close()
    return out
