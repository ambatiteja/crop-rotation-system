"""
SUSTAINABLE CROP ROTATION ADVISOR — IEEE PUBLICATION EDITION
Single-file Flask web app (app.py)

Features:
  1. Soil type input (10 Indian soil categories) with auto pH fill
  2. Bar-graph (Chart.js) showing full crop probability distribution
  3. Indian State / UT location selector
  4. Soil-type-aware ML recommendations
  5. IEEE-grade professional UI — dark navy + gold theme, animated hero,
     decorative SVG grid background, glassmorphism stat cards,
     animated counters, gold ornament dividers, professional footer

Instructions:
  pip install flask scikit-learn pandas
  python app.py
  Open http://127.0.0.1:5000
"""

from flask import Flask, render_template_string, request, send_file, redirect, url_for, flash
import numpy as np
import pandas as pd
from io import BytesIO
import datetime

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
except ImportError as e:
    raise ImportError("pip install scikit-learn") from e

app = Flask(__name__)
app.secret_key = 'crop-ieee-2025'

# ─── Constants ────────────────────────────────────────────────────────────────

INDIAN_STATES_UTS = [
    "Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh",
    "Goa","Gujarat","Haryana","Himachal Pradesh","Jharkhand","Karnataka",
    "Kerala","Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram",
    "Nagaland","Odisha","Punjab","Rajasthan","Sikkim","Tamil Nadu","Telangana",
    "Tripura","Uttar Pradesh","Uttarakhand","West Bengal",
    "Andaman & Nicobar Islands","Chandigarh",
    "Dadra & Nagar Haveli and Daman & Diu","Delhi (NCT)",
    "Jammu & Kashmir","Ladakh","Lakshadweep","Puducherry"
]

SOIL_TYPES = [
    "Alluvial Soil","Black (Regur) Soil","Red & Yellow Soil",
    "Laterite Soil","Arid / Desert Soil","Saline / Alkaline Soil",
    "Peaty / Marshy Soil","Forest / Mountain Soil",
    "Sandy Loam Soil","Clay Loam Soil",
]

SOIL_PH = {
    "Alluvial Soil":6.8,"Black (Regur) Soil":7.5,"Red & Yellow Soil":6.0,
    "Laterite Soil":5.5,"Arid / Desert Soil":8.0,"Saline / Alkaline Soil":8.5,
    "Peaty / Marshy Soil":4.5,"Forest / Mountain Soil":5.8,
    "Sandy Loam Soil":6.5,"Clay Loam Soil":7.0,
}

SOIL_NOTES = {
    "Alluvial Soil":"Highly fertile — ideal for wheat, rice, sugarcane, and vegetables.",
    "Black (Regur) Soil":"Moisture-retentive — best for cotton, soybean, and sorghum.",
    "Red & Yellow Soil":"Moderate fertility — suited for groundnut, millets, and pulses.",
    "Laterite Soil":"Low fertility — cashew, rubber, coconut, and tea can thrive.",
    "Arid / Desert Soil":"Low organic matter — drought-tolerant crops like bajra, jowar preferred.",
    "Saline / Alkaline Soil":"Needs gypsum/drainage — salt-tolerant crops like barley, beet.",
    "Peaty / Marshy Soil":"High organic matter, waterlogged — rice and jute are suitable.",
    "Forest / Mountain Soil":"Acidic, thin — fruits (apple, pear), maize can be grown.",
    "Sandy Loam Soil":"Well-drained — versatile for vegetables, groundnut, and millets.",
    "Clay Loam Soil":"High water retention — rice, wheat, and sugar-beet perform well.",
}

CROPS = ['legume','cereal','fallow','vegetable','oilseed']
CROP_DISPLAY = {
    'legume':'Legume','cereal':'Cereal','fallow':'Fallow / Cover Crop',
    'vegetable':'Vegetable','oilseed':'Oilseed',
}
CROP_EXAMPLES = {
    'legume':'e.g. Chickpea, Pigeon Pea, Lentil',
    'cereal':'e.g. Wheat, Rice, Maize, Sorghum',
    'fallow':'Rest period or green manure crop',
    'vegetable':'e.g. Tomato, Brinjal, Onion',
    'oilseed':'e.g. Mustard, Groundnut, Sunflower',
}
CROP_ICON = {'legume':'🫘','cereal':'🌾','fallow':'🌱','vegetable':'🥦','oilseed':'🌻'}
CROP_COLORS = {
    'legume':'#22c55e','cereal':'#f59e0b',
    'fallow':'#94a3b8','vegetable':'#06b6d4','oilseed':'#f97316',
}

# ─── Economic Data (per acre, Indian market averages 2024-25) ─────────────────
# cost_per_acre: INR — seed + fertiliser + irrigation + labour + misc
# yield_qtl:     quintals per acre (avg, normal conditions)
# price_per_qtl: INR MSP / market price per quintal
# grow_months:   typical growing duration in months
# grow_range:    human-readable growing period
CROP_ECONOMICS = {
    'legume': {
        'cost_per_acre': 18000,
        'yield_qtl': 7,
        'price_per_qtl': 5440,
        'grow_months': 4,
        'grow_range': '3 – 5 months',
        'best_season': 'Kharif / Rabi',
        'cost_note': 'Seeds ₹3k · Fertiliser ₹4k · Labour ₹6k · Irrigation ₹3k · Misc ₹2k',
    },
    'cereal': {
        'cost_per_acre': 25000,
        'yield_qtl': 18,
        'price_per_qtl': 2275,
        'grow_months': 4,
        'grow_range': '3.5 – 5 months',
        'best_season': 'Kharif (Rice) / Rabi (Wheat)',
        'cost_note': 'Seeds ₹2k · Fertiliser ₹7k · Labour ₹8k · Irrigation ₹5k · Misc ₹3k',
    },
    'fallow': {
        'cost_per_acre': 4000,
        'yield_qtl': 0,
        'price_per_qtl': 0,
        'grow_months': 2,
        'grow_range': '1.5 – 3 months',
        'best_season': 'Any inter-season',
        'cost_note': 'Minimal tillage ₹2k · Cover crop seed ₹1k · Misc ₹1k',
    },
    'vegetable': {
        'cost_per_acre': 40000,
        'yield_qtl': 60,
        'price_per_qtl': 1200,
        'grow_months': 3,
        'grow_range': '2 – 4 months',
        'best_season': 'Rabi / Summer',
        'cost_note': 'Seeds ₹5k · Fertiliser ₹8k · Labour ₹15k · Irrigation ₹8k · Misc ₹4k',
    },
    'oilseed': {
        'cost_per_acre': 20000,
        'yield_qtl': 8,
        'price_per_qtl': 5650,
        'grow_months': 4,
        'grow_range': '3 – 5 months',
        'best_season': 'Rabi (Mustard) / Kharif (Groundnut)',
        'cost_note': 'Seeds ₹4k · Fertiliser ₹5k · Labour ₹6k · Irrigation ₹3k · Misc ₹2k',
    },
}

def calc_economics(crop, acres):
    """Return per-acre and total economic estimates."""
    e = CROP_ECONOMICS.get(crop, CROP_ECONOMICS['cereal'])
    total_cost   = e['cost_per_acre'] * acres
    gross_rev    = e['yield_qtl'] * e['price_per_qtl'] * acres
    net_profit   = gross_rev - total_cost
    roi_pct      = round((net_profit / total_cost * 100) if total_cost > 0 else 0, 1)
    total_yield  = e['yield_qtl'] * acres
    return {
        'cost_per_acre':  e['cost_per_acre'],
        'total_cost':     total_cost,
        'yield_per_acre': e['yield_qtl'],
        'total_yield':    total_yield,
        'price_per_qtl':  e['price_per_qtl'],
        'gross_revenue':  gross_rev,
        'net_profit':     net_profit,
        'roi_pct':        roi_pct,
        'grow_months':    e['grow_months'],
        'grow_range':     e['grow_range'],
        'best_season':    e['best_season'],
        'cost_note':      e['cost_note'],
        'profitable':     net_profit > 0,
    }

def fmt_inr(n):
    """Format number as Indian currency string."""
    if abs(n) >= 100000:
        return f"₹{n/100000:.2f}L"
    elif abs(n) >= 1000:
        return f"₹{n/1000:.1f}k"
    return f"₹{int(n)}"

# ─── ML ───────────────────────────────────────────────────────────────────────

def make_data(seed=42, n=900):
    np.random.seed(seed)
    rf = np.random.normal(800,250,n).clip(100,2000)
    tp = np.random.normal(26,6,n).clip(-5,45)
    ph = np.random.normal(6.5,0.8,n).clip(4,8.5)
    st = np.random.randint(0,len(SOIL_TYPES),n)
    pc = np.random.choice(['legume','cereal','fallow','oilseed'],n,p=[.25,.45,.1,.2])
    ss = np.random.choice([1,2,3],n,p=[.45,.45,.1])
    tgt=[]
    for i in range(n):
        r,t,p,s,stv=rf[i],tp[i],ph[i],pc[i],st[i]
        if r>1000 and t<30 and s!='vegetable': c='vegetable' if np.random.rand()<.5 else 'legume'
        elif p<5.5: c='legume' if np.random.rand()<.6 else 'oilseed'
        elif p>7.8: c='cereal' if np.random.rand()<.6 else 'oilseed'
        elif s=='legume': c='cereal'
        elif s=='cereal' and r<700: c='cereal' if np.random.rand()<.7 else 'oilseed'
        elif stv in(1,9): c=np.random.choice(['cereal','oilseed'],p=[.6,.4])
        elif stv in(3,4): c=np.random.choice(['legume','oilseed'],p=[.55,.45])
        else: c=np.random.choice(CROPS,p=[.25,.3,.05,.25,.15])
        tgt.append(c)
    return pd.DataFrame({'rf':rf,'tp':tp,'ph':ph,'st':st,'pc':pc,'ss':ss,'tgt':tgt})

DATA=make_data()
le_pc=LabelEncoder(); le_tgt=LabelEncoder()
X=DATA[['rf','tp','ph','st','pc','ss']].copy()
X['pc_e']=le_pc.fit_transform(X['pc'])
Xf=X[['rf','tp','ph','st','pc_e','ss']]
y=le_tgt.fit_transform(DATA['tgt'])
MODEL=RandomForestClassifier(n_estimators=120,random_state=1)
MODEL.fit(Xf,y)

def enc(rf,tp,ph,sti,pc,ss):
    pe=int(le_pc.transform([pc])[0]) if pc in le_pc.classes_ else 0
    return np.array([[float(rf),float(tp),float(ph),int(sti),pe,int(ss)]])

def res_score(probs):
    return min(100,round(float(np.max(probs))*80+10*(0.5+np.random.rand()*.5),1))

def rot_advice(prev,rec,soil):
    p={
        ('cereal','legume'):"Excellent — legumes fix nitrogen depleted by cereals.",
        ('legume','cereal'):"Great sequence — cereals benefit from residual soil nitrogen.",
        ('cereal','oilseed'):"Oilseeds break pest cycles; consider mustard or groundnut.",
        ('legume','vegetable'):"Vegetables thrive on legume-enriched soil; monitor pests.",
        ('vegetable','fallow'):"Fallow restores soil organic matter and microbiome.",
        ('oilseed','legume'):"Legumes balance nitrogen after oilseed extraction.",
        ('cereal','vegetable'):"Good diversity — improves microbiome and breaks pest cycles.",
    }
    base=p.get((prev,rec),"")
    if not base:
        if prev==rec: base="Monocropping risk — introduce a legume to break pest cycles."
        elif rec=='legume': base="Legumes will improve soil nitrogen — excellent for soil health."
        else: base="Rotate with contrasting groups (legume vs cereal) for best results."
    note=SOIL_NOTES.get(soil,"")
    return base+(f" Soil insight: {note}" if note else "")

# ─── Template ─────────────────────────────────────────────────────────────────

TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Sustainable Crop Rotation Advisor | IEEE Project</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
  <link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Nunito:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
  :root{
    --navy:#0b1e3d; --navy2:#122649; --navy3:#1a3560;
    --gold:#c9a84c; --gold2:#e2c47a; --gold-pale:#fdf6e3;
    --emerald:#1a7a4a; --emerald2:#22c55e;
    --cream:#f9f6ef; --white:#ffffff;
    --text:#1a2030; --muted:#5a6a82;
    --card-r:16px;
    --shadow-lg:0 12px 48px rgba(11,30,61,.18);
    --shadow-md:0 4px 20px rgba(11,30,61,.10);
  }
  *,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
  html{scroll-behavior:smooth}
  body{font-family:'Nunito',sans-serif;background:var(--cream);color:var(--text);overflow-x:hidden}

  /* HERO */
  .hero{background:linear-gradient(135deg,var(--navy) 0%,var(--navy3) 55%,#1a4d28 100%);position:relative;overflow:hidden;padding:0}
  .hero-deco{position:absolute;border-radius:50%;border:1px solid rgba(201,168,76,.13);pointer-events:none}
  .hero-deco-1{width:340px;height:340px;top:-90px;right:-70px}
  .hero-deco-2{width:220px;height:220px;bottom:-70px;left:-50px}
  .hero-deco-3{width:130px;height:130px;bottom:30px;right:90px;border-color:rgba(34,197,94,.14)}
  .hero-inner{position:relative;z-index:2;padding:3.8rem 2rem 3rem;max-width:920px;margin:0 auto;display:flex;flex-direction:column;align-items:center;text-align:center}
  .ieee-ribbon{display:inline-flex;align-items:center;gap:.5rem;background:rgba(201,168,76,.15);border:1.5px solid rgba(201,168,76,.6);border-radius:50px;padding:.3rem 1.1rem;font-size:.7rem;font-weight:700;letter-spacing:2px;color:var(--gold2);text-transform:uppercase;margin-bottom:1.4rem;animation:fadeD .6s ease both}
  .ieee-ribbon .rb-dot{width:6px;height:6px;border-radius:50%;background:var(--gold);display:inline-block}
  .ornament-row{display:flex;align-items:center;gap:.8rem;width:100%;max-width:340px;margin:.9rem 0 .6rem}
  .ornament-row::before,.ornament-row::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,transparent,var(--gold),transparent)}
  .orn-diamond{width:8px;height:8px;background:var(--gold);transform:rotate(45deg);flex-shrink:0}
  .hero-title{font-family:'Cormorant Garamond',serif;font-size:clamp(2.1rem,5.5vw,3.2rem);color:var(--white);font-weight:700;line-height:1.15;animation:fadeD .7s .1s ease both}
  .hero-title em{color:var(--gold2);font-style:normal}
  .hero-sub{color:rgba(255,255,255,.68);font-size:.93rem;max-width:560px;margin:.9rem auto 0;line-height:1.68;animation:fadeD .7s .2s ease both}
  .hero-chips{display:flex;flex-wrap:wrap;gap:1rem;justify-content:center;margin-top:1.8rem;animation:fadeD .7s .3s ease both}
  .hchip{display:flex;align-items:center;gap:.4rem;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);border-radius:50px;padding:.32rem 1rem;font-size:.76rem;color:rgba(255,255,255,.78)}
  .hero-wave{display:block;width:100%;margin-bottom:-2px}

  /* SECTION LABEL */
  .sec-label{display:flex;align-items:center;gap:.6rem;font-size:.68rem;letter-spacing:2.5px;font-weight:700;text-transform:uppercase;color:var(--gold);margin-bottom:.55rem}
  .sec-label::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,var(--gold),transparent)}

  /* PANEL */
  .panel{background:var(--white);border-radius:var(--card-r);box-shadow:var(--shadow-md);border:1px solid rgba(201,168,76,.18);overflow:hidden;margin-bottom:1.75rem;animation:fadeU .5s ease both}
  .panel-hd{background:linear-gradient(90deg,var(--navy) 0%,var(--navy2) 100%);padding:.95rem 1.65rem;display:flex;align-items:center;gap:.8rem}
  .hd-icon{width:36px;height:36px;border-radius:9px;background:rgba(201,168,76,.22);border:1.5px solid var(--gold);display:flex;align-items:center;justify-content:center;font-size:1.05rem;flex-shrink:0}
  .panel-hd h2{font-family:'Cormorant Garamond',serif;font-size:1.15rem;color:var(--white);font-weight:600;margin:0}
  .panel-hd .hd-sub{font-size:.7rem;color:rgba(255,255,255,.45);margin-top:.08rem}
  .panel-bd{padding:1.8rem}

  /* FORM */
  .f-label{font-size:.75rem;font-weight:700;letter-spacing:.6px;text-transform:uppercase;color:var(--navy);margin-bottom:.3rem;display:block}
  .f-hint{font-size:.68rem;color:var(--muted);margin-top:.18rem}
  .form-control,.form-select{border:1.5px solid #dde4ef;border-radius:9px;font-family:'Nunito',sans-serif;font-size:.9rem;color:var(--text);padding:.6rem .9rem;transition:border-color .2s,box-shadow .2s;background:#fff}
  .form-control:focus,.form-select:focus{border-color:var(--gold);box-shadow:0 0 0 3px rgba(201,168,76,.14);outline:none}
  .soil-pill{margin-top:.45rem;padding:.38rem .9rem;background:var(--gold-pale);border:1px solid rgba(201,168,76,.38);border-radius:8px;font-size:.74rem;color:#7a5c00;display:flex;align-items:flex-start;gap:.45rem}
  .fancy-div{display:flex;align-items:center;gap:1rem;margin:1.3rem 0}
  .fancy-div::before,.fancy-div::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,transparent,rgba(201,168,76,.38),transparent)}
  .fancy-div span{font-size:.63rem;letter-spacing:2px;color:var(--gold);text-transform:uppercase;white-space:nowrap}

  /* BUTTONS */
  .btn-run{background:linear-gradient(135deg,var(--emerald),#0f5c35);color:#fff;border:none;border-radius:10px;padding:.78rem 2.2rem;font-family:'Nunito',sans-serif;font-weight:700;font-size:.95rem;letter-spacing:.4px;cursor:pointer;box-shadow:0 4px 16px rgba(26,122,74,.32);transition:transform .15s,box-shadow .15s;position:relative;overflow:hidden}
  .btn-run::before{content:'';position:absolute;inset:0;background:linear-gradient(135deg,rgba(255,255,255,.11),transparent);pointer-events:none}
  .btn-run:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(26,122,74,.42)}
  .btn-rst{background:transparent;border:1.5px solid #dde4ef;border-radius:10px;color:var(--muted);padding:.78rem 1.5rem;font-family:'Nunito',sans-serif;font-weight:600;font-size:.9rem;cursor:pointer;transition:border-color .2s,color .2s;text-decoration:none;display:inline-flex;align-items:center}
  .btn-rst:hover{border-color:var(--navy);color:var(--navy)}

  /* RESULT HERO BOX */
  .res-hero{background:linear-gradient(135deg,var(--navy) 0%,#1e4d2b 100%);border-radius:13px;padding:1.8rem;margin-bottom:1.3rem;position:relative;overflow:hidden}
  .res-hero::before{content:'';position:absolute;top:-30px;right:-30px;width:190px;height:190px;border-radius:50%;background:rgba(201,168,76,.08)}
  .res-hero::after{content:'';position:absolute;bottom:-50px;left:-20px;width:150px;height:150px;border-radius:50%;background:rgba(26,122,74,.15)}
  .res-lbl{font-size:.67rem;letter-spacing:2.2px;text-transform:uppercase;color:rgba(255,255,255,.48);margin-bottom:.38rem}
  .res-crop{font-family:'Cormorant Garamond',serif;font-size:2.3rem;color:var(--white);font-weight:700;line-height:1.1;position:relative;z-index:1}
  .res-eg{font-size:.8rem;color:rgba(255,255,255,.52);margin-top:.22rem;position:relative;z-index:1}
  .res-icon{font-size:3rem;position:absolute;right:1.6rem;top:50%;transform:translateY(-50%);opacity:.45;z-index:0}
  .stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:.9rem;margin-top:1.3rem;position:relative;z-index:1}
  .stat-c{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.14);border-radius:11px;padding:.9rem .7rem;text-align:center;backdrop-filter:blur(4px)}
  .stat-c .sv{font-family:'Cormorant Garamond',serif;font-size:1.9rem;color:var(--gold2);font-weight:700;line-height:1;display:block}
  .stat-c .sl{font-size:.62rem;color:rgba(255,255,255,.50);letter-spacing:.9px;text-transform:uppercase;margin-top:.3rem;display:block}

  /* ADVICE */
  .advice-strip{border-left:4px solid var(--gold);background:var(--gold-pale);border-radius:0 10px 10px 0;padding:1.05rem 1.3rem;font-size:.88rem;line-height:1.62;color:#4a3800;margin-bottom:1.1rem}
  .advice-strip strong{color:#7a5c00;display:block;margin-bottom:.28rem;font-size:.68rem;letter-spacing:1.8px;text-transform:uppercase}

  /* DISCLAIMER */
  .disclaimer{background:#f1f5fd;border:1px solid #c9d6ef;border-radius:10px;padding:.9rem 1.1rem;font-size:.76rem;color:#3a5080;display:flex;align-items:flex-start;gap:.6rem;margin-bottom:1rem}

  /* DOWNLOAD */
  .btn-dl{display:inline-flex;align-items:center;gap:.5rem;border:1.5px solid var(--emerald);border-radius:8px;color:var(--emerald);font-size:.83rem;font-weight:700;padding:.52rem 1.15rem;text-decoration:none;transition:background .2s,color .2s}
  .btn-dl:hover{background:var(--emerald);color:#fff}

  /* CHART */
  .chart-panel{background:var(--white);border-radius:var(--card-r);box-shadow:var(--shadow-md);border:1px solid rgba(201,168,76,.18);padding:1.8rem;margin-bottom:1.8rem;animation:fadeU .5s .12s ease both}
  .chart-ttl{font-family:'Cormorant Garamond',serif;font-size:1.2rem;color:var(--navy);font-weight:600;margin-bottom:.28rem}
  .chart-sub{font-size:.77rem;color:var(--muted);margin-bottom:1.3rem;line-height:1.55}

  /* FOOTER */
  .site-footer{background:var(--navy);padding:2.6rem 1rem 1.6rem;text-align:center;margin-top:2rem}
  .ft-brand{font-family:'Cormorant Garamond',serif;font-size:1.12rem;color:var(--gold2);font-weight:600;margin-bottom:.4rem}
  .ft-line{height:1px;background:linear-gradient(90deg,transparent,rgba(201,168,76,.38),transparent);margin:.78rem auto;max-width:300px}
  .ft-copy{font-size:.7rem;color:rgba(255,255,255,.32);letter-spacing:.5px}
  .ft-tags{display:flex;gap:.5rem;flex-wrap:wrap;justify-content:center;margin-top:.8rem}
  .ft-tag{background:rgba(201,168,76,.10);border:1px solid rgba(201,168,76,.22);border-radius:50px;padding:.18rem .72rem;font-size:.62rem;letter-spacing:1.2px;color:rgba(255,255,255,.40);text-transform:uppercase}

  /* ANIMATIONS */
  @keyframes fadeD{from{opacity:0;transform:translateY(-16px)}to{opacity:1;transform:none}}
  @keyframes fadeU{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}

  /* ECONOMIC PANEL */
  .econ-panel{background:var(--white);border-radius:var(--card-r);box-shadow:var(--shadow-md);border:1px solid rgba(201,168,76,.18);overflow:hidden;margin-bottom:1.75rem;animation:fadeU .5s .08s ease both}
  .econ-hd{background:linear-gradient(90deg,#1a3a1a 0%,#0b2d0b 100%);padding:.95rem 1.65rem;display:flex;align-items:center;gap:.8rem}
  .econ-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem;padding:1.5rem}
  .econ-card{border-radius:12px;padding:1.2rem 1.3rem;position:relative;overflow:hidden}
  .econ-card.cost{background:linear-gradient(135deg,#fef3c7,#fde68a);border:1.5px solid #f59e0b}
  .econ-card.revenue{background:linear-gradient(135deg,#d1fae5,#a7f3d0);border:1.5px solid #10b981}
  .econ-card.profit{background:linear-gradient(135deg,#dbeafe,#bfdbfe);border:1.5px solid #3b82f6}
  .econ-card.time{background:linear-gradient(135deg,#ede9fe,#ddd6fe);border:1.5px solid #8b5cf6}
  .econ-card.loss{background:linear-gradient(135deg,#fee2e2,#fecaca);border:1.5px solid #ef4444}
  .econ-card-icon{font-size:1.6rem;margin-bottom:.5rem;display:block}
  .econ-card-lbl{font-size:.67rem;letter-spacing:1.8px;text-transform:uppercase;font-weight:700;color:rgba(0,0,0,.45);margin-bottom:.3rem}
  .econ-card-val{font-family:'Cormorant Garamond',serif;font-size:2rem;font-weight:700;line-height:1;color:#1a2030}
  .econ-card-sub{font-size:.72rem;color:rgba(0,0,0,.45);margin-top:.3rem}
  .econ-card-badge{position:absolute;top:.8rem;right:.8rem;font-size:.65rem;font-weight:700;padding:.2rem .6rem;border-radius:50px}
  /* breakdown table */
  .econ-table{width:100%;border-collapse:collapse;font-size:.83rem}
  .econ-table th{background:#f8fafc;color:var(--navy);font-weight:700;font-size:.72rem;letter-spacing:.8px;text-transform:uppercase;padding:.6rem .9rem;border-bottom:2px solid #e2e8f0;text-align:left}
  .econ-table td{padding:.6rem .9rem;border-bottom:1px solid #f1f5f9;vertical-align:middle}
  .econ-table tr:last-child td{border-bottom:none}
  .econ-table .money{font-family:'Cormorant Garamond',serif;font-size:1.05rem;font-weight:700}
  .econ-table .money.green{color:#15803d}
  .econ-table .money.red{color:#dc2626}
  .econ-table .money.blue{color:#1d4ed8}
  .econ-table .money.amber{color:#b45309}
  .profit-bar-wrap{margin:1rem 1.5rem 1.5rem;background:#f1f5f9;border-radius:50px;height:12px;overflow:hidden}
  .profit-bar-fill{height:100%;border-radius:50px;transition:width 1.2s ease;display:flex;align-items:center}
  .roi-badge{display:inline-flex;align-items:center;gap:.3rem;padding:.3rem .9rem;border-radius:50px;font-size:.8rem;font-weight:700}
  .roi-badge.pos{background:#dcfce7;color:#166534;border:1px solid #86efac}
  .roi-badge.neg{background:#fee2e2;color:#991b1b;border:1px solid #fca5a5}
  .timeline-row{display:flex;align-items:center;gap:0;margin:1rem 1.5rem 1.5rem;overflow:hidden}
  .tl-step{flex:1;text-align:center;position:relative}
  .tl-step::after{content:'';position:absolute;top:16px;right:0;width:100%;height:2px;background:linear-gradient(90deg,var(--gold),rgba(201,168,76,.3));z-index:0}
  .tl-step:last-child::after{display:none}
  .tl-dot{width:32px;height:32px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:.9rem;border:2px solid var(--gold);background:var(--gold-pale);position:relative;z-index:1}
  .tl-lbl{font-size:.65rem;color:var(--muted);margin-top:.35rem;font-weight:600}

  @media(max-width:600px){.econ-grid{grid-template-columns:1fr}.stat-grid{grid-template-columns:repeat(2,1fr)}.panel-bd{padding:1.25rem}.hero-inner{padding:2.6rem 1.2rem 2.2rem}}
  </style>
</head>
<body>

<!-- ══════════ HERO ══════════ -->
<header class="hero">
  <div class="hero-deco hero-deco-1"></div>
  <div class="hero-deco hero-deco-2"></div>
  <div class="hero-deco hero-deco-3"></div>

  <!-- subtle SVG grid overlay -->
  <svg style="position:absolute;inset:0;width:100%;height:100%;opacity:.06;pointer-events:none" viewBox="0 0 800 240" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
    <g stroke="white" stroke-width=".5" fill="none">
      <line x1="0" y1="40"  x2="800" y2="40"/>  <line x1="0" y1="80"  x2="800" y2="80"/>
      <line x1="0" y1="120" x2="800" y2="120"/> <line x1="0" y1="160" x2="800" y2="160"/>
      <line x1="0" y1="200" x2="800" y2="200"/>
      <line x1="100" y1="0" x2="100" y2="240"/> <line x1="200" y1="0" x2="200" y2="240"/>
      <line x1="300" y1="0" x2="300" y2="240"/> <line x1="400" y1="0" x2="400" y2="240"/>
      <line x1="500" y1="0" x2="500" y2="240"/> <line x1="600" y1="0" x2="600" y2="240"/>
      <line x1="700" y1="0" x2="700" y2="240"/>
      <circle cx="100" cy="40"  r="2" fill="white"/> <circle cx="200" cy="40"  r="2" fill="white"/>
      <circle cx="300" cy="40"  r="2" fill="white"/> <circle cx="400" cy="40"  r="2" fill="white"/>
      <circle cx="500" cy="40"  r="2" fill="white"/> <circle cx="600" cy="40"  r="2" fill="white"/>
      <circle cx="100" cy="120" r="2" fill="white"/> <circle cx="300" cy="120" r="2" fill="white"/>
      <circle cx="500" cy="120" r="2" fill="white"/> <circle cx="700" cy="120" r="2" fill="white"/>
      <circle cx="200" cy="200" r="2" fill="white"/> <circle cx="400" cy="200" r="2" fill="white"/>
      <circle cx="600" cy="200" r="2" fill="white"/>
    </g>
  </svg>

  <div class="hero-inner">
    <div class="ieee-ribbon">
      <span class="rb-dot"></span>
      Crop Recommendation System
      <span class="rb-dot"></span>
    </div>

    <h1 class="hero-title">
      Sustainable <em>Crop Rotation</em><br>Advisor
    </h1>

    <div class="ornament-row">
      <div class="orn-diamond"></div>
    </div>

    <p class="hero-sub">
      A Random Forest-based climate resilience model recommending
      optimal crop sequences using soil type, seasonal rainfall,
      temperature &amp; agronomic parameters across Indian agro-climatic zones.
    </p>

    <div class="hero-chips">
      <span class="hchip">&#x26A1; Random Forest &middot; 120 Estimators</span>
      <span class="hchip">&#x1F30D; 10 Soil Categories</span>
      <span class="hchip">&#x1F4CD; 36 States &amp; UTs</span>
      <span class="hchip">&#x1F4C8; Resilience Scoring</span>
    </div>
  </div>

  <svg class="hero-wave" viewBox="0 0 1440 52" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
    <path d="M0,36 C360,4 1080,52 1440,20 L1440,52 L0,52 Z" fill="#f9f6ef"/>
  </svg>
</header>

<!-- ══════════ MAIN ══════════ -->
<main class="container py-4" style="max-width:900px">

  {% with messages = get_flashed_messages() %}
  {% if messages %}
  <div class="alert alert-danger rounded-3 mb-3">&#9888; {{ messages[0] }}</div>
  {% endif %}
  {% endwith %}

  <!-- INPUT PANEL -->
  <div class="panel">
    <div class="panel-hd">
      <div class="hd-icon">&#x1F5FA;</div>
      <div>
        <h2>Input Parameters</h2>
        <div class="hd-sub">Site &middot; Climate &middot; Soil &middot; Agronomic Data</div>
      </div>
    </div>
    <div class="panel-bd">
      <form method="post" action="/recommend">

        <div class="sec-label">Location &amp; Season</div>
        <div class="row g-3 mb-1">
          <div class="col-md-6">
            <label class="f-label">State / Union Territory</label>
            <select name="state" class="form-select">
              <option value="">&#8212; Select State / UT &#8212;</option>
              {% for st in states %}
              <option value="{{ st }}" {% if selected_state==st %}selected{% endif %}>{{ st }}</option>
              {% endfor %}
            </select>
          </div>
          <div class="col-md-6">
            <label class="f-label">Crop Season</label>
            <select name="season" class="form-select">
              <option value="1" {% if form.season=='1' %}selected{% endif %}>Kharif (June &#8211; October)</option>
              <option value="2" {% if form.season=='2' %}selected{% endif %}>Rabi (November &#8211; April)</option>
              <option value="3" {% if form.season=='3' %}selected{% endif %}>Summer (April &#8211; June)</option>
            </select>
          </div>
        </div>

        <div class="fancy-div"><span>Soil Properties</span></div>
        <div class="row g-3 mb-1">
          <div class="col-md-7">
            <label class="f-label">Soil Type</label>
            <select name="soil_type" id="soilSel" class="form-select" onchange="onSoil(this)">
              {% for s in soil_types %}
              <option value="{{ s }}" data-ph="{{ soil_ph[s] }}" {% if form.soil_type==s %}selected{% endif %}>{{ s }}</option>
              {% endfor %}
            </select>
            <div class="soil-pill"><span>&#x1F30D;</span><span id="soilPillTxt">{{ soil_notes[form.soil_type or soil_types[0]] }}</span></div>
          </div>
          <div class="col-md-5">
            <label class="f-label">Soil pH</label>
            <input name="soil_ph" id="soilPH" class="form-control" type="number" step="0.1" min="4" max="9.5" required value="{{ form.soil_ph or '6.8' }}">
            <span class="f-hint">Auto-populated from soil type &#8212; adjust if needed</span>
          </div>
        </div>

        <div class="fancy-div"><span>Climate Variables</span></div>
        <div class="row g-3 mb-4">
          <div class="col-md-4">
            <label class="f-label">Rainfall (mm)</label>
            <input name="rainfall" class="form-control" type="number" step="1" min="50" max="3000" required value="{{ form.rainfall or '800' }}">
            <span class="f-hint">Seasonal total</span>
          </div>
          <div class="col-md-4">
            <label class="f-label">Avg Temperature (&#176;C)</label>
            <input name="temp" class="form-control" type="number" step="0.5" min="-5" max="50" required value="{{ form.temp or '26' }}">
            <span class="f-hint">Seasonal mean</span>
          </div>
          <div class="col-md-4">
            <label class="f-label">Previous Crop</label>
            <select name="previous_crop" class="form-select">
              <option value="cereal"    {% if form.previous_crop=='cereal'    %}selected{% endif %}>Cereal</option>
              <option value="legume"    {% if form.previous_crop=='legume'    %}selected{% endif %}>Legume</option>
              <option value="oilseed"   {% if form.previous_crop=='oilseed'   %}selected{% endif %}>Oilseed</option>
              <option value="fallow"    {% if form.previous_crop=='fallow'    %}selected{% endif %}>Fallow</option>
              <option value="vegetable" {% if form.previous_crop=='vegetable' %}selected{% endif %}>Vegetable</option>
            </select>
            <span class="f-hint">Previous season's crop</span>
          </div>
        </div>

        <div class="fancy-div"><span>Farm Area</span></div>
        <div class="row g-3 mb-4">
          <div class="col-md-5">
            <label class="f-label">Farm Area (Acres)</label>
            <input name="acres" class="form-control" type="number" step="0.5" min="0.5" max="10000" required value="{{ form.acres or '1' }}">
            <span class="f-hint">Enter total cultivable area for cost &amp; profit estimation</span>
          </div>
          <div class="col-md-7 d-flex align-items-end">
            <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:9px;padding:.6rem 1rem;font-size:.78rem;color:#166534;width:100%">
              &#x1F4B0; Economic analysis (cost, yield, profit) will be generated based on your acreage and the recommended crop.
            </div>
          </div>
        </div>

        <div class="d-flex gap-2 flex-wrap align-items-center">
          <button class="btn-run" type="submit">&#x1F52C; &nbsp;Analyze &amp; Recommend</button>
          <a href="/" class="btn-rst">&#8635; &nbsp;Reset</a>
        </div>

      </form>
    </div>
  </div>

  <!-- RESULTS -->
  {% if result %}

  <div class="panel">
    <div class="panel-hd">
      <div class="hd-icon">&#x2705;</div>
      <div>
        <h2>Recommendation Output</h2>
        <div class="hd-sub">{{ result.state or 'Farm Location' }} &middot; {{ result.soil_type }}</div>
      </div>
    </div>
    <div class="panel-bd">

      <div class="res-hero">
        <div class="res-lbl">Recommended Next Crop</div>
        <div class="res-crop">{{ crop_display[result.recommended] }}</div>
        <div class="res-eg">{{ crop_examples[result.recommended] }}</div>
        <div class="res-icon">{{ crop_icon[result.recommended] }}</div>
        <div class="stat-grid">
          <div class="stat-c"><span class="sv" id="confV">0</span><span class="sl">Model Confidence %</span></div>
          <div class="stat-c"><span class="sv" id="resV">0</span><span class="sl">Resilience / 100</span></div>
          <div class="stat-c"><span class="sv">RF</span><span class="sl">Random Forest</span></div>
        </div>
      </div>

      <div class="advice-strip">
        <strong>&#x1F33F; Agronomic Rotation Advice</strong>
        {{ result.rotation_advice }}
      </div>

      <!-- ECONOMIC ANALYSIS PANEL -->
      <div class="econ-panel" style="border-radius:12px;overflow:hidden;margin-bottom:1.25rem">
        <div class="econ-hd">
          <div class="hd-icon" style="background:rgba(201,168,76,.22)">&#x1F4B0;</div>
          <div>
            <h2 style="font-family:'Cormorant Garamond',serif;font-size:1.12rem;color:#fff;font-weight:600;margin:0">Economic Analysis</h2>
            <div style="font-size:.7rem;color:rgba(255,255,255,.45);margin-top:.06rem">
              Cost &middot; Yield &middot; Revenue &middot; Profit &mdash; for {{ econ.acres }} acre{{ 's' if econ.acres != 1 else '' }}
            </div>
          </div>
          <div style="margin-left:auto">
            <span class="roi-badge {{ 'pos' if econ.profitable else 'neg' }}">
              {{ 'ROI ' + econ.roi_pct|string + '%' if econ.profitable else 'Low Return' }}
            </span>
          </div>
        </div>

        <!-- 4-card stat grid -->
        <div class="econ-grid">
          <div class="econ-card cost">
            <span class="econ-card-icon">&#x1F4B8;</span>
            <div class="econ-card-lbl">Total Investment</div>
            <div class="econ-card-val" id="econCost">&#8377;0</div>
            <div class="econ-card-sub">&#8377;{{ '{:,}'.format(econ.cost_per_acre) }} / acre &times; {{ econ.acres }} acre{{ 's' if econ.acres != 1 else '' }}</div>
            <span class="econ-card-badge" style="background:#fef3c7;color:#92400e">COST</span>
          </div>

          <div class="econ-card time">
            <span class="econ-card-icon">&#x23F3;</span>
            <div class="econ-card-lbl">Growing Duration</div>
            <div class="econ-card-val">{{ econ.grow_range }}</div>
            <div class="econ-card-sub">Best season: {{ econ.best_season }}</div>
            <span class="econ-card-badge" style="background:#ede9fe;color:#5b21b6">TIMELINE</span>
          </div>

          <div class="econ-card revenue">
            <span class="econ-card-icon">&#x1F33E;</span>
            <div class="econ-card-lbl">Gross Revenue</div>
            <div class="econ-card-val" id="econRev">&#8377;0</div>
            <div class="econ-card-sub">{{ econ.total_yield }} qtl &times; &#8377;{{ '{:,}'.format(econ.price_per_qtl) }}/qtl</div>
            <span class="econ-card-badge" style="background:#d1fae5;color:#065f46">REVENUE</span>
          </div>

          <div class="econ-card {{ 'profit' if econ.profitable else 'loss' }}">
            <span class="econ-card-icon">{{ '&#x1F4C8;' if econ.profitable else '&#x1F4C9;' }}</span>
            <div class="econ-card-lbl">Net Profit</div>
            <div class="econ-card-val" id="econProfit">&#8377;0</div>
            <div class="econ-card-sub">After all costs &middot; {{ econ.roi_pct }}% ROI</div>
            <span class="econ-card-badge" style="background:{{ '#dbeafe' if econ.profitable else '#fee2e2' }};color:{{ '#1e40af' if econ.profitable else '#991b1b' }}">{{ 'PROFIT' if econ.profitable else 'LOSS' }}</span>
          </div>
        </div>

        <!-- Profit bar -->
        <div style="padding:0 1.5rem .5rem">
          <div style="display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted);margin-bottom:.4rem">
            <span>Cost &#8594; Revenue breakdown</span>
            <span>{{ econ.roi_pct }}% return on investment</span>
          </div>
          <div class="profit-bar-wrap">
            <div class="profit-bar-fill" id="profitBar" style="width:0%;background:{{ 'linear-gradient(90deg,#22c55e,#15803d)' if econ.profitable else 'linear-gradient(90deg,#ef4444,#b91c1c)' }}"></div>
          </div>
        </div>

        <!-- Detailed breakdown table -->
        <div style="padding:0 1.5rem 1.5rem">
          <div class="sec-label" style="margin-bottom:.6rem">Detailed Breakdown</div>
          <table class="econ-table">
            <thead>
              <tr>
                <th>Parameter</th>
                <th>Per Acre</th>
                <th>Total ({{ econ.acres }} Acres)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>&#x1F33F; Growing Duration</td>
                <td colspan="2">{{ econ.grow_range }} &nbsp;<span style="color:var(--muted);font-size:.75rem">({{ econ.best_season }})</span></td>
              </tr>
              <tr>
                <td>&#x1F4B8; Cultivation Cost</td>
                <td><span class="money amber">&#8377;{{ '{:,}'.format(econ.cost_per_acre) }}</span></td>
                <td><span class="money amber">&#8377;{{ '{:,}'.format(econ.total_cost) }}</span></td>
              </tr>
              <tr>
                <td>&#x1F4E6; Expected Yield</td>
                <td><span class="money blue">{{ econ.yield_per_acre }} qtl</span></td>
                <td><span class="money blue">{{ econ.total_yield }} qtl</span></td>
              </tr>
              <tr>
                <td>&#x1F4B5; Market Price</td>
                <td colspan="2"><span class="money" style="color:#0369a1">&#8377;{{ '{:,}'.format(econ.price_per_qtl) }} / quintal</span> <span style="color:var(--muted);font-size:.72rem">(MSP / avg market rate 2024-25)</span></td>
              </tr>
              <tr>
                <td>&#x1F4CA; Gross Revenue</td>
                <td><span class="money green">&#8377;{{ '{:,}'.format(econ.yield_per_acre * econ.price_per_qtl) }}</span></td>
                <td><span class="money green">&#8377;{{ '{:,}'.format(econ.gross_revenue) }}</span></td>
              </tr>
              <tr style="background:#f8fafc;font-weight:700">
                <td><strong>&#x2728; Net Profit</strong></td>
                <td><span class="money {{ 'green' if econ.profitable else 'red' }}">&#8377;{{ '{:,}'.format(econ.yield_per_acre * econ.price_per_qtl - econ.cost_per_acre) }}</span></td>
                <td><span class="money {{ 'green' if econ.profitable else 'red' }}">&#8377;{{ '{:,}'.format(econ.net_profit) }}</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Growing timeline visual -->
        <div style="padding:0 1.5rem .5rem">
          <div class="sec-label" style="margin-bottom:.6rem">Crop Calendar</div>
        </div>
        <div class="timeline-row">
          <div class="tl-step"><div class="tl-dot">&#x1F331;</div><div class="tl-lbl">Land Prep &amp; Sowing</div></div>
          <div class="tl-step"><div class="tl-dot">&#x1F4A7;</div><div class="tl-lbl">Growth &amp; Irrigation</div></div>
          <div class="tl-step"><div class="tl-dot">&#x1F33C;</div><div class="tl-lbl">Flowering</div></div>
          <div class="tl-step"><div class="tl-dot">&#x1F33E;</div><div class="tl-lbl">Maturation</div></div>
          <div class="tl-step"><div class="tl-dot">&#x1F69C;</div><div class="tl-lbl">Harvest &amp; Sale</div></div>
        </div>

        <!-- Cost breakdown note -->
        <div style="margin:0 1.5rem 1.5rem;background:#f9f6ef;border:1px solid rgba(201,168,76,.3);border-radius:8px;padding:.7rem 1rem;font-size:.74rem;color:#7a5c00">
          <strong>Cost Breakdown:</strong> {{ econ.cost_note }}
        </div>
      </div>
      <!-- /ECONOMIC ANALYSIS PANEL -->

      <div class="disclaimer">
        <span style="font-size:1rem;flex-shrink:0">&#x2139;&#xFE0F;</span>
        <span>Outputs are generated by a Random Forest classifier trained on a synthetic agro-climatic dataset.
        Treat results as advisory guidance; validate with regional agricultural extension services before operational use.</span>
      </div>

      <a class="btn-dl" href="/download_text?state={{ result.state }}&soil={{ result.soil_type }}&prev={{ result.prev_crop }}&rec={{ result.recommended }}&score={{ result.resilience }}&acres={{ econ.acres }}&cost={{ econ.total_cost }}&profit={{ econ.net_profit }}&months={{ econ.grow_range }}&roi={{ econ.roi_pct }}">
        &#x2B07; &nbsp;Export Full Report (.txt)
      </a>
    </div>
  </div>

  <!-- CHART PANEL -->
  <div class="chart-panel">
    <div class="sec-label">Probabilistic Analysis</div>
    <div class="chart-ttl">Crop Probability Distribution</div>
    <div class="chart-sub">
      Relative likelihood (%) assigned by the Random Forest model to each candidate crop
      given the entered agro-climatic and soil parameters.
    </div>
    <canvas id="probChart" height="95"></canvas>
  </div>

  <script>
  (function(){
    function counter(id,target,ms){
      var el=document.getElementById(id);if(!el)return;
      var start=null;
      function step(ts){if(!start)start=ts;var p=Math.min((ts-start)/ms,1);el.textContent=Math.round(p*target);if(p<1)requestAnimationFrame(step);}
      requestAnimationFrame(step);
    }
    counter('confV',{{ result.confidence_percent }},900);
    counter('resV', {{ result.resilience }},1100);

    /* economic animated counters */
    function counterFmt(id,target,ms,prefix){
      var el=document.getElementById(id);if(!el)return;
      var start=null;
      function step(ts){
        if(!start)start=ts;var p=Math.min((ts-start)/ms,1);
        var v=Math.round(p*target);
        if(v>=100000) el.textContent=(prefix||'')+(v/100000).toFixed(2)+'L';
        else if(v>=1000) el.textContent=(prefix||'')+(v/1000).toFixed(1)+'k';
        else el.textContent=(prefix||'')+v;
        if(p<1)requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    }
    counterFmt('econCost',  {{ econ.total_cost }},    1100, '₹');
    counterFmt('econRev',   {{ econ.gross_revenue }},  1300, '₹');
    counterFmt('econProfit',Math.abs({{ econ.net_profit }}), 1500, '{{ "-₹" if not econ.profitable else "₹" }}');

    /* profit bar */
    setTimeout(function(){
      var pct = Math.min(Math.abs({{ econ.roi_pct }}), 200) / 2;
      var bar = document.getElementById('profitBar');
      if(bar) bar.style.width = pct + '%';
    }, 400);

    var labels={{ chart_labels|tojson }};
    var values={{ chart_values|tojson }};
    var colors={{ chart_colors|tojson }};
    var ctx=document.getElementById('probChart').getContext('2d');
    new Chart(ctx,{
      type:'bar',
      data:{labels:labels,datasets:[{
        label:'Probability (%)',data:values,
        backgroundColor:colors.map(function(c){return c+'bb'}),
        borderColor:colors,borderWidth:2.5,borderRadius:10,borderSkipped:false
      }]},
      options:{
        responsive:true,
        animation:{duration:950,easing:'easeOutQuart'},
        plugins:{
          legend:{display:false},
          tooltip:{
            backgroundColor:'#0b1e3d',titleColor:'#e2c47a',
            bodyColor:'rgba(255,255,255,.85)',padding:13,
            borderColor:'rgba(201,168,76,.4)',borderWidth:1,
            callbacks:{label:function(c){return ' '+c.parsed.y.toFixed(1)+'%'}}
          }
        },
        scales:{
          y:{beginAtZero:true,max:100,
             title:{display:true,text:'Probability (%)',color:'#5a6a82',font:{size:11,family:'Nunito'}},
             grid:{color:'rgba(0,0,0,.05)'},ticks:{color:'#5a6a82',font:{size:11}}},
          x:{grid:{display:false},ticks:{color:'#1a2030',font:{size:11.5,family:'Nunito',weight:'600'}}}
        }
      }
    });
  })();
  </script>
  {% endif %}

</main>

<!-- ══════════ FOOTER ══════════ -->
<footer class="site-footer">
  <div class="ft-brand">&#x1F33E; Sustainable Crop Rotation Advisor</div>
  <div class="ft-line"></div>
  <div class="ft-copy">Generated {{ generated_time }} &nbsp;&middot;&nbsp; Climate-Resilient Crop Intelligence System</div>
  <div class="ft-tags">
    <span class="ft-tag">Machine Learning</span>
    <span class="ft-tag">Precision Agriculture</span>
    <span class="ft-tag">Climate Resilience</span>
    <span class="ft-tag">Agro-Climatic Zones</span>
    <span class="ft-tag">Random Forest</span>
    <span class="ft-tag">Soil Science</span>
  </div>
</footer>

<script>
var SOIL_NOTES={{ soil_notes|tojson }};
var SOIL_PH={{ soil_ph|tojson }};
function onSoil(sel){
  var v=sel.value;
  document.getElementById('soilPH').value=SOIL_PH[v]||6.5;
  document.getElementById('soilPillTxt').textContent=SOIL_NOTES[v]||'';
}
</script>
</body>
</html>
"""

# ─── Routes ───────────────────────────────────────────────────────────────────

def _ctx_base():
    return dict(
        result=None, form={}, selected_state='',
        states=INDIAN_STATES_UTS, soil_types=SOIL_TYPES,
        soil_ph=SOIL_PH, soil_notes=SOIL_NOTES,
        crop_display=CROP_DISPLAY, crop_examples=CROP_EXAMPLES, crop_icon=CROP_ICON,
        econ={},
        chart_labels=[], chart_values=[], chart_colors=[],
        generated_time=datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'),
    )

@app.route('/', methods=['GET'])
def index():
    return render_template_string(TEMPLATE, **_ctx_base())

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        rainfall  = float(request.form['rainfall'])
        temp      = float(request.form['temp'])
        soil_ph_v = float(request.form['soil_ph'])
        soil_type = request.form['soil_type']
        prev_crop = request.form['previous_crop']
        season    = int(request.form['season'])
        state     = request.form.get('state','')
        acres     = float(request.form.get('acres', 1) or 1)
        acres     = max(0.5, min(acres, 10000))
    except Exception as e:
        flash("Invalid input: "+str(e)); return redirect(url_for('index'))

    sti   = SOIL_TYPES.index(soil_type) if soil_type in SOIL_TYPES else 0
    arr   = enc(rainfall, temp, soil_ph_v, sti, prev_crop, season)
    probs = MODEL.predict_proba(arr)[0]
    ap    = {le_tgt.inverse_transform([i])[0]: float(probs[i]) for i in range(len(probs))}

    pred_idx = int(np.argmax(probs))
    rec      = le_tgt.inverse_transform([pred_idx])[0]
    conf     = round(100*float(probs[pred_idx]),1)
    rs       = res_score(probs)
    advice   = rot_advice(prev_crop, rec, soil_type)

    econ_data = calc_economics(rec, acres)
    econ_data['acres'] = acres

    sc = sorted(CROPS, key=lambda c: ap.get(c,0), reverse=True)
    ctx = _ctx_base()
    ctx.update(
        result=dict(recommended=rec, confidence_percent=conf, resilience=rs,
                    rotation_advice=advice, soil_type=soil_type, state=state, prev_crop=prev_crop),
        form=dict(rainfall=rainfall, temp=temp, soil_ph=soil_ph_v,
                  soil_type=soil_type, previous_crop=prev_crop, season=str(season), acres=acres),
        selected_state=state,
        econ=econ_data,
        chart_labels=[CROP_DISPLAY[c] for c in sc],
        chart_values=[round(ap.get(c,0)*100,1) for c in sc],
        chart_colors=[CROP_COLORS[c] for c in sc],
    )
    return render_template_string(TEMPLATE, **ctx)

@app.route('/download_text')
def download_text():
    state  = request.args.get('state','N/A')
    soil   = request.args.get('soil','N/A')
    prev   = request.args.get('prev','unknown')
    rec    = request.args.get('rec','unknown')
    score  = request.args.get('score','0')
    acres  = request.args.get('acres','1')
    cost   = request.args.get('cost','N/A')
    profit = request.args.get('profit','N/A')
    months = request.args.get('months','N/A')
    roi    = request.args.get('roi','N/A')
    lines=[
        "="*60,
        "   SUSTAINABLE CROP ROTATION ADVISOR ",
        "="*60,
        f"  State / UT       : {state}",
        f"  Soil Type        : {soil}",
        f"  Previous Crop    : {prev}",
        f"  Recommended Crop : {CROP_DISPLAY.get(rec,rec)}",
        f"  Examples         : {CROP_EXAMPLES.get(rec,'')}",
        f"  Resilience Score : {score} / 100",
        "",
        "  ── ECONOMIC ANALYSIS ──────────────────────────────",
        f"  Farm Area        : {acres} acre(s)",
        f"  Growing Period   : {months}",
        f"  Total Cost       : INR {cost}",
        f"  Net Profit       : INR {profit}",
        f"  Return on Invest : {roi}%",
        "",
        f"  Generated        : {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "  NOTE: Economic figures based on 2024-25 MSP/market averages.",
        "  Validate with local agricultural extension services.",
        "="*60,
    ]
    bio=BytesIO("\n".join(lines).encode())
    bio.seek(0)
    return send_file(bio, download_name='crop_recommendation.txt', as_attachment=True)

if __name__=='__main__':
    print("\n  Sustainable Crop Rotation Advisor ")
    print("  http://127.0.0.1:5000\n")
    app.run(debug=True)