"""Normalize Iranian car and panel names. Never use model-generated prices."""
import re,unicodedata
from urllib.parse import urlparse

def norm(s):
    s=unicodedata.normalize('NFKC',s).lower().translate(str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يكى','01234567890123456789یکی'))
    s=re.sub(r'[\u200c\u200d\u200e\u200f\u0640]|[\u064b-\u065f]','',s)
    s=re.sub('[^a-z0-9آ-ی]+',' ',s).strip()
    s=re.sub(r'\b(پژو|پراید|peugeot|pride|بسترن|besturn|bestune)(?=\d)',r'\1 ',s)
    s=re.sub(r'\b(b|x|s|j|m) +(\d+)\b',r'\1\2',s)
    return ' '.join(s.split())
ALIASES={
'پژو':'peugeot|peugot|پژو','پارس':'pars|پارس','پراید':'pride|پراید','تیبا':'tiba|تیبا',
'سمند':'samand|سمند','دنا':'dena|دنا','پلاس':'plus|پلاس','کوییک':'quick|quik|کوییک|کوئیک',
'ساینا':'saina|ساینا','شاهین':'shahin|شاهین','تارا':'tara|تارا','رانا':'runna|rana|رانا',
'ال90':'logan|l90|تندر90|ال90','بسترن':'besturn|bestune|بسترن','فاو':'faw|فاو',
'جک':'jac|جک','ام وی ام':'mvm','چری':'chery','هیوندای':'hyundai','رنو':'renault',
'مزدا':'mazda','تویوتا':'toyota','کیا':'kia','سایپا':'saipa','فونیکس':'fownix',
'لیفان':'lifan','دانگ فنگ':'dongfeng','هاوال':'haval','هایما':'haima',
'ساندرو':'sandero','توربو':'turbo','جلو':'front','عقب':'rear','صندوق':'صندوق','درب':'در|درب',
'کاپوت':'کاپوت|کاپت','چراغ':'چراغ','چپ':'چپ','راست':'راست'}
WORDS={a:word for word,aliases in ALIASES.items() for a in aliases.split('|')}
def common(s):
    x=' '.join(WORDS.get(w,w) for w in norm(s).split())
    x=re.sub(r'\bبی (30|50)\b',r'b\1',x)
    x=re.sub(r'\b(فاو|سایپا) (?=بسترن|پراید|کوییک|تیبا|ساینا|شاهین)','',x)
    x=re.sub(r'\b(تندر|ال) 90\b','ال90',x)
    x=x.replace('درب صندوق عقب','درب صندوق').replace('درب موتور','کاپوت')
    return x.strip()
def carname(raw):
    if not re.fullmatch(r'[a-zA-Z0-9آ-ی۰-۹٠-٩ \u200c.+-]{2,68}',raw):raise ValueError('Enter only a make, model and optional trim.')
    s=common(raw.replace('+',' پلاس '))
    s=s.replace('هاچ بک','هاچبک').replace('صندوق دار','صندوقدار')
    if s in ('بسترن 30','بسترن 50'):s='بسترن b'+s.split()[1]
    if s in ('b30','b50'):s='بسترن '+s
    if s in ('206','207','405'):s='پژو '+s
    if not s or s in ('پژو','جک','رنو','فاو','هایما','کیا','سایپا','بسترن','مزدا','هیوندای','تویوتا','چری','ام وی ام','فونیکس') or len(s.split())>9 or (not re.search('[آ-ی]',s) and not re.search('[a-z]',s)):
        raise ValueError('Enter a specific car model, for example Peugeot 206 or Besturn B30.')
    return s
PARTS={
'trunk lid':'درب صندوق','hood':'کاپوت','front bumper':'سپر جلو','rear bumper':'سپر عقب',
'grille':'جلو پنجره','front windshield':'شیشه جلو','rear windshield':'شیشه عقب',
'roof':'سقف','front fender':'گلگیر جلو','rear quarter panel':'گلگیر عقب',
'front door':'درب جلو','rear door':'درب عقب','headlight':'چراغ جلو','tail light':'چراغ عقب',
'front fog lamp':'مه شکن جلو','rear fog lamp':'مه شکن عقب','side mirror':'آینه بغل',
'rocker panel':'رکاب','front side window':'شیشه درب جلو','rear side window':'شیشه درب عقب'}
SIDE=set(list(PARTS)[8:])
def partname(part):
    s=part.lower().strip()
    side='چپ' if 'left' in s.split() else 'راست' if 'right' in s.split() else ''
    base=' '.join(w for w in s.split() if w not in ('right','left'))
    if base=='quarter panel':base='rear quarter panel'
    if base not in PARTS or (base in SIDE and not side):return None
    return (PARTS[base]+' '+side).strip()
def eligible(report,part):
    ins=report.get('inspection',{})
    if report.get('mode')!='vlm-call' or ins.get('review')!='reviewed':return 'Run Luna review first. No search was made.'
    p=next((x for x in ins['panels'] if x['part']==part),None)
    if not p:return 'This part is not in the retained report.'
    if not any(t.get('part_review') is False and any(e['agreement']=='High' and (e.get('best_iou') or 0)>=.30 for e in t['evidence']) for t in p['damage_types']):
        return 'No high-agreement region with a reliable part assignment.'
    if not partname(part):return 'Part or vehicle side is uncertain. No search was made.'
    return None

def tokens(s):return set(common(s).split())
def matches(title,car,part):
    text=common(title)
    want=tokens(car)|tokens(part)
    have=set(text.split())
    if not want<=have:return False
    if any(x in text for x in ['بسته 2','بسته دو','دو عدد','2 عدد','دوعددی','جفت','یک جفت','پرداخت اقساط','قسطی','دست دوم','دومین','چراغ روی صندوق']):return False
    if (have-want)&tokens('صندوقدار دار هاچبک هاچ پلاس sd توربو تیپ دستی اتومات'):return False
    # Disallow other components, accessories and bundled or used parts.
    excluded=tokens('قفل زه دستگیره لولا جک براکت پایه پوسته تقویت شلگیر استیل لاستیک لاستیکی آرم نوشته برچسب قاب فلاپ توری سنسور دوربین شیشه چراغ راهنما پروژکتور طلق نمد سیم کشی موتور دیاق سپر محافظ اسپویلر استوک کارکرده دست دوم ست جفت آینه تیغه لاستیک خار روکش رکاب لامپ نوار کاور سینی بست درپوش ضامن پمپ گاز فنر نوار آبندی مغزی ضربه گیر دیفیوزر فلاشر لیست دسته بندی لوازم قطعات آستر چپ راست عقب جلو درب کاپوت گلگیر صندوق چراغ کابل کشویی جلوپنجره')
    if (have-want)&excluded:return False
    if '207' in have and '206' in want:return False
    if any(w not in want and re.fullmatch(r'[a-z]*\d+[a-z]*',w) for w in have):return False
    return True
DOMAINS={'torob.com','mohsen-yadak.com','chinestor.com','digipartshop.com','yadakmarket.com','digicarshop.com','chinayadaki.ir','yadakpart.com','yadakmall.com','yadakpars.com','iranpartshop.com','yadakplus.com','yadakland.com','yadak118.com','yadakbar.com','digikala.com','isaco.ir','yadakyar.com','emdadyadak.com'}
def host(url):
    try:
        u=urlparse(url)
        if u.scheme!='https' or u.port or u.username or u.password or not u.hostname or '\\' in url or not re.fullmatch('[a-zA-Z0-9.-]+',u.netloc):return ''
        name=u.hostname.removeprefix('www.')
        if name not in DOMAINS:return ''
        if name=='torob.com' and not u.path.startswith('/p/'):return ''
        return name
    except ValueError:return ''

def amount(raw):
    s=unicodedata.normalize('NFKC',raw)
    s=''.join(str(unicodedata.digit(ch)) if ch.isdigit() else ch for ch in s)
    money=r'([0-9]{1,3}(?:[,٬٫.][0-9]{3})+|[0-9]{5,12})'
    s=s.replace('ريال','ریال')
    m=re.fullmatch(r'\s*(تومان|ریال)?\s*'+money+r'\s*(تومان|ریال)?\s*',s)
    if not m or bool(m[1])==bool(m[3]):return None
    v=int(re.sub(r'\D','',m[2]))
    if (m[1] or m[3])=='ریال':v//=10
    return v if 10000<=v<=2000000000 else None
