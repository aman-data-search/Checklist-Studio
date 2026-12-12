"""CheckList Studio - visual theme (deep-teal glass look, serif display + clean sans)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,500;0,600;1,400;1,500&family=DM+Sans:wght@400;500;600&display=swap');

:root{
  --abyss:#032624; --deep:#074240; --teal:#0F6462; --sea:#3E9190; --mist:#BFDDE2; --paper:#E8F1F4;
  --ink:#0A2E2D; --mut:#587677; --line:rgba(7,66,64,.14); --coral:#F2605C; --coral-d:#DE4A46;
  --glass:rgba(255,255,255,.66); --serif:'Playfair Display',Georgia,serif; --sans:'DM Sans',system-ui,sans-serif;
}
html{scroll-behavior:smooth;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--paper)!important;}
.stApp{font-family:var(--sans)!important;color:var(--ink);}
button,input,textarea,[data-baseweb]{font-family:var(--sans)!important;}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],[data-testid="stDecoration"],footer{display:none!important;}
.block-container{max-width:1240px!important;padding:14px 18px 28px!important;}
h1,h2,h3,h4{font-family:var(--serif)!important;font-weight:400!important;color:var(--ink)!important;letter-spacing:-.01em;}
[id]{scroll-margin-top:96px;}
.stApp h2,.stApp h3{padding:0!important;}
[role="tab"]::after,[role="tab"]::before{display:none!important;}

/* ---------- nav ---------- */
.nav{position:fixed;top:18px;left:0;right:0;z-index:9999;display:flex;justify-content:space-between;align-items:center;
  padding:0 clamp(18px,3.4vw,44px);pointer-events:none;}
.nav>*{pointer-events:auto;}
.brand{display:flex;align-items:center;gap:10px;color:#fff!important;text-decoration:none!important;
  background:rgba(3,38,36,.55);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid rgba(255,255,255,.14);padding:8px 18px 8px 10px;border-radius:999px;}
.mark{position:relative;width:34px;height:22px;}
.mark i{position:absolute;top:0;width:22px;height:22px;border-radius:50%;}
.mark i:first-child{left:0;border:2.5px solid #fff;}
.mark i:last-child{left:12px;background:#fff;}
.brand b{font-weight:600;font-size:.95rem;letter-spacing:.01em;line-height:1.05;}
.brand b span{display:block;font-weight:400;opacity:.7;font-size:.72rem;}
.pills{display:flex;gap:8px;align-items:center;}
.pills a{color:#EAF6F5!important;text-decoration:none!important;font-size:.84rem;font-weight:500;padding:10px 20px;border-radius:999px;
  background:rgba(3,38,36,.55);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.14);
  transition:background .2s,border-color .2s;}
.pills a:hover{background:rgba(15,100,98,.85);border-color:rgba(255,255,255,.35);}
.pills a.cta{background:var(--coral);border-color:var(--coral);color:#fff!important;}
.pills a.cta:hover{background:var(--coral-d);}
@media(max-width:860px){.pills a:not(.cta){display:none;}.brand b span{display:none;}}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:30px;min-height:760px;text-align:center;
  background:linear-gradient(180deg,#022523 0%,#08403E 24%,#2F7C7C 50%,#8DBFC5 72%,#DCEAEF 92%,var(--paper) 100%);}
.orb-top{position:absolute;left:50%;top:-520px;width:960px;height:960px;margin-left:-480px;border-radius:50%;
  background:radial-gradient(circle at 50% 78%,rgba(120,210,205,.20),rgba(2,38,36,.18) 48%,rgba(1,26,25,.55) 100%);
  box-shadow:inset 0 -2px 0 rgba(190,240,236,.45),inset 0 -40px 90px rgba(104,200,196,.28),0 30px 80px rgba(0,30,28,.35);
  border:1px solid rgba(190,240,236,.16);}
.orb-bot{position:absolute;left:50%;top:67%;width:1180px;height:1180px;margin-left:-590px;border-radius:50%;
  background:linear-gradient(180deg,rgba(255,255,255,.96) 0%,rgba(226,239,243,.94) 22%,rgba(214,232,238,.96) 100%);
  box-shadow:0 -3px 0 rgba(255,255,255,.95),0 -10px 40px rgba(120,205,210,.55),inset 0 14px 34px rgba(255,255,255,.9);}
.orb-bot::before{content:"";position:absolute;inset:-3px;border-radius:50%;padding:3px;
  background:conic-gradient(from 200deg,rgba(255,255,255,0) 0deg,rgba(255,120,100,.9) 142deg,rgba(255,255,255,.95) 160deg,
   rgba(90,170,255,.9) 178deg,rgba(255,255,255,0) 215deg,rgba(255,255,255,0) 360deg);
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;
  filter:blur(.6px);opacity:.75;}
.hero-in{position:relative;z-index:2;padding:160px 24px 0;}
.hero h1{font-size:clamp(40px,6.4vw,84px);line-height:1.08;color:#F2FBFA!important;margin:0 auto;max-width:900px;}
.hero h1 em{font-style:italic;}
.hero .sub{color:rgba(232,246,245,.9);font-size:1.1rem;margin:20px 0 0;}
.hero-cta{display:inline-flex;align-items:center;gap:12px;margin-top:30px;color:#fff!important;text-decoration:none!important;
  background:rgba(3,38,36,.88);border:1px solid rgba(255,255,255,.28);padding:8px 10px 8px 24px;border-radius:999px;
  font-weight:500;font-size:.92rem;backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:background .2s;}
.hero-cta:hover{background:rgba(3,38,36,.8);}
.hero-cta span{display:grid;place-items:center;width:34px;height:34px;border-radius:50%;background:var(--coral);font-size:1rem;}
.pair{position:absolute;z-index:3;left:50%;bottom:34px;transform:translateX(-50%);width:min(520px,86%);text-align:left;
  background:rgba(255,255,255,.74);border:1px solid rgba(255,255,255,.95);border-radius:20px;padding:6px 20px;
  box-shadow:0 24px 60px rgba(8,60,62,.22);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);}
.pair .r{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:13px 0;}
.pair .r+.r{border-top:1px solid var(--line);}
.pair .t{font-family:var(--sans);font-size:1.12rem;font-weight:500;color:var(--ink);line-height:1.15;}
.pair .t u{text-decoration:underline wavy var(--coral);text-underline-offset:5px;text-decoration-thickness:1px;}
.pair .p{font-size:.78rem;font-weight:600;white-space:nowrap;padding:5px 12px;border-radius:999px;}
.p.pos{background:#D9F0EA;color:#0A5A4C;} .p.neg{background:#FDE0DE;color:#B0342F;}
@media(max-width:700px){.hero{min-height:700px}.hero-in{padding-top:140px}.pair .t{font-size:.95rem}.orb-top{top:-560px}}

/* ---------- sections ---------- */
.sec{text-align:center;margin:84px auto 30px;max-width:760px;}
.sec h2{font-size:clamp(30px,4vw,48px);line-height:1.12;margin:0;}
.sec p{color:var(--mut);font-size:1.02rem;line-height:1.65;margin:14px 0 0;}
.glass{background:var(--glass);border:1px solid rgba(255,255,255,.95);border-radius:26px;padding:26px 28px;
  box-shadow:0 22px 60px rgba(8,66,64,.08);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);}
.ptitle{font-family:var(--serif);font-size:1.45rem;color:var(--ink);margin:0 0 2px;}
.psub{color:var(--mut);font-size:.88rem;margin:0 0 16px;}

/* stepper */
.steps{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin:0 0 22px;}
.step{display:flex;align-items:center;gap:10px;padding:8px 18px 8px 8px;border-radius:999px;background:rgba(255,255,255,.6);
  border:1px solid var(--line);font-size:.86rem;color:var(--mut);}
.step b{display:grid;place-items:center;width:26px;height:26px;border-radius:50%;background:rgba(7,66,64,.1);color:var(--deep);font-size:.78rem;}
.step.on{color:var(--ink);background:#fff;border-color:rgba(7,66,64,.3);}
.step.done{color:var(--ink);} .step.done b{background:var(--teal);color:#fff;}

/* widgets */
div[class*="st-key-panel_"]{background:var(--glass);border:1px solid rgba(255,255,255,.95);border-radius:26px;padding:26px 28px;
  box-shadow:0 22px 60px rgba(8,66,64,.08);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);}
[data-testid="stFileUploader"] section{background:rgba(255,255,255,.8);border:1.5px dashed rgba(15,100,98,.45);border-radius:20px;padding:18px;}
[data-testid="stFileUploader"] section:hover{border-color:var(--teal);}
[data-testid="stFileUploader"] small{color:var(--mut);}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:999px;border:1px solid rgba(7,66,64,.3);
  background:rgba(255,255,255,.7);color:var(--deep);font-weight:500;font-size:.9rem;padding:.55rem 1.5rem;transition:all .2s;}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{background:var(--deep);color:#fff;border-color:var(--deep);}
.stButton>button[kind="primary"],[data-testid="stFormSubmitButton"]>button[kind="primary"]{background:var(--coral);border-color:var(--coral);color:#fff;
  font-size:1rem;padding:.8rem 2rem;box-shadow:0 14px 34px rgba(242,96,92,.32);}
.stButton>button[kind="primary"]:hover,[data-testid="stFormSubmitButton"]>button[kind="primary"]:hover{background:var(--coral-d);border-color:var(--coral-d);}
.stDownloadButton>button{background:var(--deep);color:#fff;border-color:var(--deep);}
.stDownloadButton>button:hover{background:var(--teal);border-color:var(--teal);}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="textarea"],.stTextInput input,.stTextArea textarea{
  border-radius:16px!important;background:rgba(255,255,255,.85)!important;border-color:var(--line)!important;}
[data-baseweb="tag"]{background:var(--deep)!important;border-radius:999px!important;}
[data-baseweb="checkbox"]:has(input:checked)>span:first-child{background:var(--teal)!important;border-color:var(--teal)!important;}
[data-testid="stCheckbox"] label p{font-size:1.02rem;font-weight:500;color:var(--ink);}
[data-testid="stAlert"]{border-radius:18px;}
[data-testid="stExpander"]{border-radius:18px;border-color:var(--line);background:rgba(255,255,255,.55);}
[data-testid="stDataFrame"]{border-radius:18px;overflow:hidden;border:1px solid var(--line);}

/* tabs as pills */
[role="tablist"]{gap:4px;background:rgba(255,255,255,.65);padding:5px;border-radius:999px;width:fit-content;margin:0 auto 26px;border:1px solid var(--line);}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"],[role="tablist"]>:not([role="tab"]){display:none!important;}
[role="tab"]{cursor:pointer;}
[role="tab"]{height:auto!important;padding:10px 24px!important;border-radius:999px!important;background:transparent!important;font-size:.9rem!important;font-weight:500!important;color:var(--mut)!important;}
[role="tab"][aria-selected="true"]{background:var(--deep)!important;color:#fff!important;}
[role="tab"][aria-selected="true"] p{color:#fff!important;}
[role="tabpanel"]{padding-top:4px!important;}

/* trap cards */
div[class*="st-key-trap_"]{background:rgba(255,255,255,.72);border:1.5px solid var(--line);border-radius:20px;padding:10px 18px 8px;
  margin-bottom:8px;transition:border-color .2s,box-shadow .2s,background .2s;}
div[class*="st-key-trap_"]:hover{border-color:rgba(15,100,98,.4);}
div[class*="st-key-trap_"]:has(input:checked){border-color:var(--teal);background:#fff;box-shadow:0 12px 30px rgba(15,100,98,.14);}
.tmeta{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin:-10px 0 4px 30px;font-size:.82rem;color:var(--mut);line-height:1.5;}
.tag{font-size:.72rem;font-weight:600;padding:2px 10px;border-radius:999px;background:rgba(15,100,98,.12);color:var(--deep);}
.tag.dir{background:rgba(242,96,92,.14);color:#B0342F;} .tag.mft{background:rgba(62,145,144,.2);color:#0A4A49;}
.tex{margin:0 0 4px 30px;font-size:.95rem;color:var(--ink);}
.tex s{opacity:.6;text-decoration:none;color:var(--mut);} .tex i{color:var(--coral-d);font-style:normal;}

/* results */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:6px 0 22px;}
.kpi{background:#fff;border-radius:22px;padding:18px 20px;border:1px solid var(--line);}
.kpi .v{font-family:var(--serif);font-size:2.2rem;line-height:1;color:var(--deep);}
.kpi .l{color:var(--mut);font-size:.84rem;margin-top:6px;}
.bars{display:grid;gap:12px;}
.bar{display:grid;grid-template-columns:200px 1fr 60px;align-items:center;gap:14px;font-size:.88rem;}
.bar .tr{height:12px;border-radius:999px;background:rgba(7,66,64,.1);overflow:hidden;}
.bar .fl{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--sea),var(--deep));}
.bar .n{text-align:right;font-weight:600;color:var(--deep);}
.pc{background:#fff;border:1px solid var(--line);border-radius:20px;padding:16px 20px;margin-bottom:10px;}
.pc .h{display:flex;gap:8px;align-items:center;font-size:.78rem;color:var(--mut);margin-bottom:8px;}
.pc .o{color:var(--mut);font-size:.95rem;line-height:1.5;} .pc .m{font-size:1.02rem;font-weight:500;line-height:1.5;color:var(--ink);margin-top:2px;}
.pc mark{background:rgba(242,96,92,.2);color:#9E2B27;border-radius:6px;padding:0 4px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;}
.chip{background:#fff;border:1px solid var(--line);color:var(--deep);padding:6px 14px;border-radius:999px;font-size:.82rem;font-weight:500;}
.chip.d{background:var(--deep);color:#fff;border-color:var(--deep);}

/* how / why / about */
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;}
.fc{background:var(--glass);border:1px solid rgba(255,255,255,.95);border-radius:26px;padding:28px 26px;box-shadow:0 22px 60px rgba(8,66,64,.07);}
.fc .n{display:grid;place-items:center;width:40px;height:40px;border-radius:50%;background:var(--deep);color:#fff;font-weight:600;margin-bottom:16px;}
.fc h3{font-size:1.5rem;margin:0 0 8px;} .fc p{color:var(--mut);font-size:.95rem;line-height:1.7;margin:0;}
.two{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-top:16px;}
.two h3{font-size:1.5rem;margin:0 0 10px;} .two p{color:var(--mut);font-size:.95rem;line-height:1.7;margin:0 0 12px;}
table.cap{width:100%;border-collapse:collapse;font-size:.9rem;}
table.cap th{text-align:left;font-weight:600;color:var(--mut);font-size:.8rem;padding:8px 6px;border-bottom:1px solid var(--line);}
table.cap td{padding:11px 6px;border-bottom:1px solid var(--line);color:var(--ink);vertical-align:top;}
table.cap tr:last-child td{border-bottom:none;}
.team{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;}
.mem{display:flex;align-items:center;gap:14px;background:var(--glass);border:1px solid rgba(255,255,255,.95);border-radius:22px;padding:16px 18px;font-size:.98rem;}
.mem span{flex:none;display:grid;place-items:center;width:46px;height:46px;border-radius:50%;background:linear-gradient(140deg,var(--sea),var(--abyss));color:#fff;font-family:var(--serif);font-size:1.2rem;}
.info{background:var(--deep);color:#E5F4F3;border-radius:26px;padding:30px;}
.info h3{color:#fff!important;font-size:1.8rem;margin:0 0 10px;} .info p{margin:0 0 14px;line-height:1.6;font-size:.95rem;}
.foot{margin-top:70px;background:linear-gradient(180deg,var(--deep),var(--abyss));border-radius:30px;padding:44px 30px 26px;text-align:center;color:#CFE6E5;}
.foot .big{font-family:var(--serif);font-size:clamp(26px,3.6vw,40px);color:#fff;margin-bottom:18px;}
.foot nav{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-bottom:26px;}
.foot nav a{color:#fff!important;text-decoration:none!important;border:1px solid rgba(255,255,255,.25);padding:8px 20px;border-radius:999px;font-size:.84rem;}
.foot nav a:hover{background:rgba(255,255,255,.12);}
.foot small{opacity:.7;font-size:.8rem;}
@media(max-width:860px){.flow,.two,.team{grid-template-columns:1fr}.kpis{grid-template-columns:1fr 1fr}.bar{grid-template-columns:120px 1fr 44px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}

/* module 6 */
.pc .p{font-size:.72rem;font-weight:600;padding:3px 12px;border-radius:999px;}
.probs{display:grid;gap:6px;margin:12px 0 8px;}
.prow{display:grid;grid-template-columns:62px 82px 1fr 40px 62px;align-items:center;gap:10px;font-size:.8rem;}
.prow .pl{color:var(--mut);} .prow .pv{font-weight:600;color:var(--ink);font-size:.76rem;}
.pbar{height:8px;border-radius:999px;background:rgba(7,66,64,.1);overflow:hidden;} .pbar i{display:block;height:100%;border-radius:999px;}
.prow .pn{text-align:right;font-weight:600;color:var(--deep);}
.pd{font-weight:600;font-size:.78rem;text-align:right;} .pd.dn{color:#B0342F;} .pd.up{color:#0A5A4C;}
.note{font-size:.82rem;color:var(--mut);border-top:1px solid var(--line);padding-top:8px;margin-top:6px;}
.brief{display:grid;grid-template-columns:1.3fr 1fr;gap:22px;align-items:center;}
.brief p{color:var(--mut);font-size:.95rem;line-height:1.7;margin:0;} .brief h3{font-size:1.5rem;margin:0 0 8px;}
/* module 6 - model leaderboard */
.mcards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:6px 0 22px;}
.mcard{background:#fff;border:1px solid var(--line);border-top:5px solid var(--sea);border-radius:22px;padding:18px 20px;}
.mcard.pass{border-top-color:#1B9A7B;} .mcard.fail{border-top-color:var(--coral);}
.mcard .rk{font-size:.72rem;color:var(--mut);font-weight:700;letter-spacing:.05em;text-transform:uppercase;display:flex;justify-content:space-between;align-items:center;}
.mcard .nm{font-family:var(--serif);font-size:1.3rem;color:var(--ink);margin:6px 0 8px;word-break:break-word;line-height:1.2;}
.mcard .v{font-family:var(--serif);font-size:2.4rem;line-height:1;color:var(--deep);}
.mcard .v small{font-family:var(--sans);font-size:.8rem;color:var(--mut);margin-left:6px;}
.mcard .why{font-size:.8rem;color:var(--mut);margin-top:10px;line-height:1.45;}
.cnote{color:var(--mut);font-size:.82rem;margin:-6px 4px 14px;line-height:1.5;}
@media(max-width:860px){.brief{grid-template-columns:1fr}.prow{grid-template-columns:54px 70px 1fr 36px}.prow .pd{display:none}}
</style>
"""

NAV_HTML = """
<div class="nav">
  <a class="brand" href="#top" target="_self"><span class="mark"><i></i><i></i></span><b>CheckList<span>Studio</span></b></a>
  <div class="pills">
    <a href="#generator" target="_self">Generator</a>
    <a href="#how" target="_self">How it works</a>
    <a href="#why" target="_self">Why CheckList</a>
    <a href="#about" target="_self">About</a>
    <a class="cta" href="#generator" target="_self">Start testing</a>
  </div>
</div>
<div id="top"></div>
"""

HERO_HTML = """
<div class="hero">
  <div class="orb-top"></div><div class="orb-bot"></div>
  <div class="hero-in">
    <h1>Accuracy isn&rsquo;t trust.<br>It&rsquo;s <em>tested.</em></h1>
    <p class="sub">Precision in every sentence.</p>
    <a class="hero-cta" href="#generator" target="_self">Build a stress suite <span>&darr;</span></a>
  </div>
  <div class="pair">
    <div class="r"><div class="t">The service was great</div><span class="p pos">POSITIVE 0.94</span></div>
    <div class="r"><div class="t">The <u>servce</u> was <u>graet</u></div><span class="p neg">NEGATIVE 0.61 &middot; flipped</span></div>
  </div>
</div>
"""
