import re

from datetime import date

def strict_date(v):
    m=re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})",v.strip())
    if not m:return None
    mm,dd,yy=map(int,m.groups());yy=yy+2000 if len(m[3])==2 else yy
    try:return date(yy,mm,dd)
    except ValueError:return None

