"""The ExaAI dashboard: one self-contained HTML document (no outside fonts, scripts or images), because it is
served through an SSH tunnel and must work on any laptop. It reads /api/state every few seconds (see hub_state.py)."""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ExaAI</title>
<script>/* pick light or dark before the first paint, so a reload does not flash the other theme */
(function(){ var t=null; try{ t=localStorage.getItem("bhaskera-theme"); }catch(e){} var q=(location.search.match(/[?&]theme=(light|dark)/)||[])[1];
  document.documentElement.setAttribute("data-theme", q||t||(window.matchMedia&&window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")); })();</script>
<script>/* show the page named in the address from the first paint (route() takes over once the page has loaded) */
/* The address names the page as the menu does (#/training, #/models); the page code keeps its own short ids. Old addresses still work. */
window.XSLUG={home:"jobs",overview:"home",train:"training",evaluate:"evaluation",serve:"inference",access:"access",registry:"models",datasets:"datasets",cluster:"cluster",mlflow:"mlflow"};
/* The section is the last part of the address (/datasets); XBASE is what comes before it, so the page also works under a portal prefix. */
window.XFROM=function(s){ if(!s) return "home"; for(var k in XSLUG) if(XSLUG[k]===s) return k; return XSLUG[s]?s:"home"; };
(function(){ var parts=location.pathname.split("/"), last=parts[parts.length-1], known=false; for(var k in XSLUG) if(XSLUG[k]===last) known=true;
  window.XBASE=known?parts.slice(0,-1).join("/")+"/":location.pathname.replace(/[^\/]*$/,"");
  var h=/^#\/(\w*)/.exec(location.hash||"");               /* an old #/page address: show it at its new address */
  if(h){ last=XSLUG[XFROM(h[1])]; known=true; try{ history.replaceState(null,"",XBASE+last+location.search); }catch(e){} }
  window.XCUR=known?last:""; })();
window.XROUTE=function(){ return XFROM(window.XCUR); };
(function(){ var r=XROUTE();
  document.write('<style id="preroute">.view:not([data-view="'+r+'"]){display:none!important}.view[data-view="'+r+'"]{display:block!important}</style>'); })();</script>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='40 195 345 365'%3E%3Cdefs%3E%3ClinearGradient id='g1' x1='0' y1='1' x2='1' y2='0'%3E%3Cstop offset='0' stop-color='%230050FF'/%3E%3Cstop offset='1' stop-color='%2300C8FF'/%3E%3C/linearGradient%3E%0A%3ClinearGradient id='g2' x1='0' y1='1' x2='0.4' y2='0'%3E%3Cstop offset='0' stop-color='%230046F0'/%3E%3Cstop offset='1' stop-color='%231AA3FF'/%3E%3C/linearGradient%3E%0A%3ClinearGradient id='g3' x1='0' y1='0' x2='0' y2='1'%3E%3Cstop offset='0' stop-color='%2300C8FF'/%3E%3Cstop offset='1' stop-color='%230A6CFF'/%3E%3C/linearGradient%3E%3C/defs%3E%3Cpolygon fill='url%28%23g1%29' points='135,347 242,268 370,204 298,308'/%3E%3Cpolygon fill='url%28%23g2%29' points='298,308 370,204 370,438 298,501'/%3E%3Cpolygon fill='url%28%23g1%29' points='60,443 167,374 269,337 216,404'/%3E%3Cpolygon fill='url%28%23g2%29' points='216,404 269,337 269,482 216,531'/%3E%3Cpolygon fill='url%28%23g1%29' points='52,513 106,460 186,433 140,490'/%3E%3Cpolygon fill='url%28%23g2%29' points='140,490 186,433 186,508 140,551'/%3E%3C/svg%3E">
<style>
:root{
  --bg:#f4f4f4; --surface:#ffffff; --surface-2:#e8e8e8; --border:#e0e0e0; --border-strong:#8d8d8d; --text:#161616; --muted:#525252;
  --radius:0; --radius-sm:0; --shadow-1:none; --shadow-2:0 2px 6px rgba(0,0,0,.3);
  --ring:0 0 0 2px #0f62fe;
  --ink:#161616; --paper:#f4f4f4;
  --accent:#0f62fe; --accent-ink:#0043ce; --accent-soft:#d0e2ff;
  --ok:#198038; --ok-soft:#defbe6; --warn:#8e6a00; --warn-soft:#fcf4d6; --bad:#da1e28; --bad-soft:#fff1f1;
  --info:#0043ce; --info-soft:#edf5ff;
  --serif:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
:root[data-theme="dark"]{
  --bg:#161616; --surface:#262626; --surface-2:#393939; --border:#393939; --border-strong:#6f6f6f; --text:#f4f4f4; --muted:#c6c6c6; --shadow-1:none; --shadow-2:0 2px 6px rgba(0,0,0,.6); --ring:0 0 0 2px #78a9ff;
  --ink:#f4f4f4; --paper:#161616; --accent:#78a9ff; --accent-ink:#a6c8ff; --accent-soft:#001d6c;
  --ok:#42be65; --ok-soft:#044317; --warn:#f1c21b; --warn-soft:#302400; --bad:#ff8389; --bad-soft:#520408; --info:#78a9ff; --info-soft:#001d6c;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#161616; --surface:#262626; --surface-2:#393939; --border:#393939; --border-strong:#6f6f6f; --text:#f4f4f4; --muted:#c6c6c6; --shadow-1:none; --shadow-2:0 2px 6px rgba(0,0,0,.6); --ring:0 0 0 2px #78a9ff;
  --ink:#f4f4f4; --paper:#161616; --accent:#78a9ff; --accent-ink:#a6c8ff; --accent-soft:#001d6c;
  --ok:#42be65; --ok-soft:#044317; --warn:#f1c21b; --warn-soft:#302400; --bad:#ff8389; --bad-soft:#520408; --info:#78a9ff; --info-soft:#001d6c;
}}
*{box-sizing:border-box} html{-webkit-text-size-adjust:100%}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 var(--sans)}
a{color:inherit;text-decoration:none}
button{font:inherit;color:inherit;cursor:pointer}
.wrap{max-width:1280px;margin:0 auto;padding:0 24px}
.top{position:sticky;top:0;z-index:30;background:var(--surface);border-bottom:1px solid var(--border)}
.top .wrap{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;column-gap:16px;height:64px}
.brand{display:flex;align-items:center;gap:11px;border-radius:0;justify-self:start;min-width:0}
/* three columns of which the outer two are equal, so the menus sit in the middle of the bar */
.tright{justify-self:end;display:flex;align-items:center;gap:8px}
.brand .logo{width:34px;height:34px;flex:none;display:block;filter:drop-shadow(0 1px 2px rgba(20,40,80,.25))}
.brand b{display:block;font:650 20px/1.05 var(--sans);letter-spacing:-.015em;color:var(--text)} .brand small{display:block;color:var(--muted);font-size:12.5px;font-weight:500;letter-spacing:.02em;margin-top:3px;white-space:nowrap}
.spacer{flex:1}
#updated{display:inline-block;width:16ch;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-variant-numeric:tabular-nums}
.pill{font-size:13.5px;color:var(--muted);display:inline-flex;align-items:center;gap:7px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);display:inline-block;box-shadow:0 0 0 3px var(--ok-soft)}
.dot.stale{background:var(--bad)}
.icon-btn{width:32px;height:32px;display:grid;place-items:center;border:1px solid var(--border);background:transparent;border-radius:var(--radius-sm);transition:background .12s,border-color .12s}
.icon-btn:hover{border-color:var(--border-strong);background:var(--surface-2)}
.icon-btn svg{width:16px;height:16px}
main{padding:6px 0 60px}
h2{font:400 21px/1.4 var(--sans);margin:30px 0 12px;display:flex;align-items:baseline;gap:10px}
h2 .count{font:13px var(--mono);color:var(--muted)}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow-1);padding:0 20px;margin-bottom:12px}
.job{padding:18px 22px 20px}
.job-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 14px}
.job-name{font:400 21px/1.4 var(--sans)}
.muted{color:var(--muted)}
.mono{font-family:var(--mono)}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:600;padding:2px 9px 2px 8px;border-radius:999px;background:var(--surface-2)}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.b-ok{color:var(--ok);background:var(--ok-soft)} .b-warn{color:var(--warn);background:var(--warn-soft)} .b-bad{color:var(--bad);background:var(--bad-soft)} .b-info{color:var(--info);background:var(--info-soft)} .b-mute{color:var(--muted)}
.chip{font:13px var(--mono);color:var(--muted);padding:0}
.chip+.chip::before{content:"/";margin:0 8px;color:var(--border)}
.meta{display:flex;flex-wrap:wrap;gap:0;margin-left:auto}
.bar{height:6px;border-radius:99px;background:var(--surface-2);overflow:hidden}
.bar>i{display:block;height:100%;background:var(--ink);transition:width .6s ease}
.warnbar{background:var(--warn-soft);color:var(--warn);border-radius:0;padding:10px 14px;margin:14px 0 0;font-size:14.5px;line-height:1.5}
.runfoot{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px 14px;border-top:1px solid var(--border);font-size:14px}.runfoot .spacer{flex:1}
.dstat{display:inline-flex;align-items:center;font-size:13px;font-weight:600;padding:2px 9px;border-radius:999px}.dstat.ok{color:var(--ok);background:var(--ok-soft)}.dstat.changed{color:var(--warn);background:var(--warn-soft)}.dstat.missing{color:var(--bad);background:var(--bad-soft)}
.dlcard{border:1px solid var(--border);border-radius:0;background:var(--surface);padding:12px 14px;margin-bottom:14px}.dlcard b{font-weight:650}
.dlrow{display:flex;flex-direction:column;gap:5px;margin-bottom:12px}.dlrow>label{font-size:13px;font-weight:650;letter-spacing:.04em;text-transform:none;color:var(--muted)}.dlrow input[type=text],.dlrow input[type=password],.dlrow textarea{width:100%}
#modeldl td,#datadl td{border-bottom:1px solid var(--border)}
.dlcell{display:inline-flex;align-items:center;gap:8px;vertical-align:middle}
.dlbar{display:inline-block;width:96px;height:4px;background:var(--surface-2);box-shadow:inset 0 0 0 1px var(--border);overflow:hidden}
.dlbar>i{display:block;height:100%;background:var(--accent,#0f62fe);transition:width .6s ease}
.dlbar.sm{width:48px}
.dlpct{font:13px var(--mono);color:var(--muted);min-width:32px}
.dlspin{width:10px;height:10px;border:2px solid var(--accent,#0f62fe);border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite}
.dlprog{margin:10px 0 2px}.dlprog .row{display:flex;justify-content:space-between;gap:12px;font-size:14px;margin-bottom:6px}
.bar.wait>i{width:30%;animation:slide 1.6s ease-in-out infinite;background:var(--muted)}@keyframes slide{0%{margin-left:-30%}100%{margin-left:100%}}
.btn.end{margin-left:auto}
.bar.thin{height:4px} .bar.thin>i{background:var(--muted)} .bar.hot>i{background:var(--warn)}
.progress{margin:14px 0 16px}
.eta{margin:8px 0 0;font-size:13.5px;color:var(--muted)}.eta b{color:var(--text);font-weight:600}
.ended{margin-top:18px}.ended h3{font-size:14px;font-weight:600;color:var(--muted);margin:0 0 8px;text-transform:none;letter-spacing:.06em}
.ended .row{display:flex;gap:10px;align-items:flex-start;padding:10px 0;border-top:1px solid var(--border)}.ended .row:first-of-type{border-top:0}
.ended .what{flex:1;min-width:0}.ended .why{margin:4px 0 0;padding:0;list-style:none;font-size:13.5px;color:var(--muted)}.ended .why li{margin:2px 0;overflow-wrap:anywhere}
.gpuw{position:relative}.gpupop{position:absolute;right:0;top:100%;margin-top:10px;z-index:45;min-width:340px;padding:12px 14px;background:var(--surface);border:1px solid var(--border);border-radius:0;box-shadow:var(--shadow-2);font-size:14px}
.gpupop table{width:100%;border-collapse:collapse}.gpupop th,.gpupop td{padding:5px 6px;text-align:right;white-space:nowrap}.gpupop th:first-child,.gpupop td:first-child{text-align:left}
.gpupop th{font-weight:600;color:var(--muted);font-size:13px;border-bottom:1px solid var(--border)}.gpupop td.free{font-weight:700}.gpupop .zero{color:var(--muted)}
.progress .row{display:flex;justify-content:space-between;font-size:13.5px;color:var(--muted);margin-bottom:6px}
.progress .row b{color:var(--text)}
.progress .row.tl{margin:10px 0 5px;font-size:13px}
.live-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--accent);margin-right:7px;vertical-align:1px;animation:pulse 1.4s ease-in-out infinite}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:0;margin:16px 0}
.tile{padding:2px 14px;border-right:0;border-left:0}
.tiles .tile:first-child{padding-left:0}
.tiles .tile:not(:first-child){border-left:1px solid var(--border)}
.tile .k{font-size:12px;color:var(--muted);text-transform:none;letter-spacing:.07em}
.tile .v{font:500 21px/1.3 var(--mono);margin-top:1px}
.tile .v small{font-size:13px;color:var(--muted)}
.nodes{display:grid;grid-template-columns:repeat(auto-fill,minmax(176px,1fr));gap:14px 18px;margin:6px 0 14px}
.node{padding:6px 0 0;border-top:1px solid var(--border)}
.node .h{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px}
.node .h b{font-family:var(--mono);font-weight:600}
.gpu{display:flex;align-items:center;gap:7px;font:12.5px var(--mono);color:var(--muted);margin-top:4px}
.gpu .bar{flex:1;height:4px}
.gpu span:last-child{width:32px;text-align:right}
.actions{display:flex;flex-wrap:wrap;gap:8px}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;min-height:32px;border:1px solid var(--border-strong);background:var(--surface);color:var(--text);border-radius:var(--radius-sm);padding:5px 13px;font-weight:550;font-size:14px;transition:background .12s,border-color .12s,color .12s}
.btn:hover{background:var(--surface-2);border-color:var(--text)}
.btn.danger{background:var(--bad);color:#fff;border-color:var(--bad)}.btn.primary{background:var(--ink);color:var(--paper);border-color:var(--ink)}
.btn.primary:hover{background:var(--accent);border-color:var(--accent);color:#fff}
.btn[aria-disabled=true]{opacity:.4;pointer-events:none}
.btn:disabled{opacity:.4;pointer-events:none}
.btn svg{width:14px;height:14px}
.btn.small{min-height:26px;padding:2px 10px;font-size:13px}
.empty{padding:28px 0}
.empty h3{margin:4px 0;font:600 17px var(--sans)} .empty p{margin:4px 0;color:var(--muted);max-width:560px}
code,.code{font:13.5px var(--mono);background:var(--surface-2);border-radius:0;padding:1px 6px}
pre.code{padding:9px 12px;display:inline-block;text-align:left;margin:10px 0 0}
.tablebox{overflow:hidden}
.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:10px 0;border-bottom:1px solid var(--border)}
.tools input{flex:1;min-width:160px;border:0;border-bottom:1px solid var(--border);background:transparent;color:var(--text);padding:5px 2px;font:inherit}
.tools input:focus{outline:0;border-bottom-color:var(--ink)}
.seg{display:inline-flex;gap:16px}
.seg button{border:0;background:transparent;padding:4px 0;font-size:13.5px;color:var(--muted);border-bottom:2px solid transparent}
.seg button:hover{color:var(--text)}
.seg button[aria-pressed=true]{color:var(--text);font-weight:650;border-bottom-color:var(--accent)}
.seg button:disabled{opacity:.4}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px}
th{font-size:12px;text-transform:none;letter-spacing:.07em;color:var(--muted);font-weight:600;text-align:left;padding:11px 12px 9px 0;white-space:nowrap;border-bottom:1px solid var(--border)}
td{padding:12px 12px 12px 0;border-bottom:1px solid var(--border);white-space:nowrap}
tr:last-child td{border-bottom:0}
tbody tr:hover td{background:var(--surface-2)}
td.num,th.num{text-align:right;font-family:var(--mono);font-size:13.5px}
td a.run{font-weight:600;display:inline-block;max-width:240px;overflow:hidden;text-overflow:ellipsis;vertical-align:bottom;white-space:nowrap}
td a.run:hover{text-decoration:underline;text-underline-offset:3px}
.note-card{padding:22px;color:var(--muted);text-align:center}
.more{margin-top:24px;border:1px solid var(--border);border-radius:var(--radius);background:var(--surface);padding:0 16px}
.more summary{cursor:pointer;color:var(--muted);font-size:14px;padding:10px 0}
.more summary:hover{color:var(--text)}
.more summary .bad{color:var(--bad);font-weight:650}
.more>div{padding:2px 0 8px}
.more h3{margin:14px 0 6px;font-size:12px;text-transform:none;letter-spacing:.07em;color:var(--muted);font-weight:600}
.part{margin:11px 0}
.part .row{display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 10px;font-size:13.5px;margin-bottom:5px}
.part .row b{white-space:nowrap}
.note{font-size:13.5px;color:var(--muted)}
.bad-node{padding:8px 0;border-top:1px solid var(--border);font-size:13.5px}
.runact{display:flex;gap:6px;justify-content:flex-end}
.rowmenu{display:inline-block}.rowmenu>summary{list-style:none;cursor:pointer;user-select:none}.rowmenu>summary::-webkit-details-marker{display:none}
.rowmenu>summary svg{width:10px;height:10px;margin-left:2px;fill:none;stroke:currentColor;stroke-width:1.6;transition:transform .15s}.rowmenu[open]>summary svg{transform:rotate(180deg)}
.rowmenu-list{position:fixed;z-index:60;min-width:160px;display:flex;flex-direction:column;gap:2px;padding:6px;background:var(--surface);border:1px solid var(--border);border-radius:0;box-shadow:var(--shadow-2);text-align:left}
.rowmenu-list .btn{justify-content:flex-start;width:100%;border-color:transparent;background:transparent}.subhead{font-size:15px;font-weight:600;margin:20px 0 8px}.subhead:first-of-type{margin-top:4px}.mtab{table-layout:fixed;width:100%}.mtab td.ell{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.rowsview{border-collapse:collapse;font-size:13px;width:100%}.rowsview th{position:sticky;top:0;background:var(--surface-2);text-align:left;padding:6px 10px;white-space:nowrap}.rowsview td{padding:6px 10px;border-top:1px solid var(--border);vertical-align:top;max-width:420px;white-space:pre-wrap;word-break:break-word}.rowmenu-list .btn:hover{background:var(--surface-2)}
.runact .btn.primary{background:transparent;color:var(--accent);border-color:var(--accent)}
.runact .btn.primary:hover{background:var(--accent);color:#fff}
.quiet{padding:26px 22px;color:var(--muted);background:var(--surface);border:1px dashed var(--border-strong);border-radius:var(--radius);display:flex;flex-wrap:wrap;gap:12px 18px;align-items:center;justify-content:space-between}
.quiet .actions{gap:8px}
footer{color:var(--muted);font-size:13.5px;margin-top:40px;padding-top:14px;border-top:1px solid var(--border)}
footer a{text-decoration:underline;text-underline-offset:3px}
dialog{width:min(980px,96vw);height:min(860px,92vh);display:none;flex-direction:column;overflow:hidden;padding:0;border:1px solid var(--border-strong);border-radius:0;background:var(--surface);color:var(--text);box-shadow:var(--shadow-2)}
dialog[open]{display:flex}
dialog::backdrop{background:rgba(31,28,23,.5);}
.dlg-head{display:flex;align-items:center;gap:10px;padding:12px 22px;border-bottom:1px solid var(--border)}
.dlg-head b{font:400 19px var(--sans)}
.logpath{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 22px;border-bottom:1px solid var(--border);font-size:13.5px}.logpath code{font:13px var(--mono);word-break:break-all;flex:1;min-width:0}
#logtext{margin:0;padding:14px 18px;background:#14120d;color:#d9d2c0;font:13px/1.55 var(--mono);height:62vh;overflow:auto;white-space:pre-wrap;word-break:break-word}
.skeleton{height:90px;background:var(--surface-2)}
/* chat */
.chat-head{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;justify-content:space-between;padding:12px 24px;border-bottom:1px solid var(--border)}
.chat-controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center}
.chat-controls select,.chat-controls input[type=range]{accent-color:var(--accent)}
.chat-controls select{border:1px solid var(--border);background:transparent;color:var(--text);border-radius:var(--radius-sm);padding:4px 6px;font:inherit}
.chat-controls label{display:flex;align-items:center;gap:6px;font-size:13.5px}
.msgs{padding:20px 24px;overflow:auto;display:flex;flex-direction:column;gap:20px}
.msg{max-width:78ch;white-space:pre-wrap;word-break:break-word;line-height:1.6}
.msg.user{align-self:flex-end;background:var(--acs);color:var(--tx);padding:8px 14px;border-radius:var(--r)}
.msg.bot{align-self:flex-start}
.msg.bot:empty::after{content:"thinking…";color:var(--muted)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-self:stretch}
.pair.n3{grid-template-columns:1fr 1fr 1fr}.pair.n4{grid-template-columns:1fr 1fr 1fr 1fr}
@media (max-width:760px){.pair{grid-template-columns:1fr}}
.pair .col{border:1px solid var(--bd);border-radius:var(--rs);padding:12px 16px;min-width:0}
.pair .col small{display:block;font-size:13px;font-weight:600;margin-bottom:6px;color:var(--tx2)}
.pair .col .txt{white-space:pre-wrap;word-break:break-word;line-height:1.6}
.pair .col .txt:empty::after{content:"thinking…";color:var(--muted)}
.composer{display:flex;gap:10px;padding:16px 24px;border-top:1px solid var(--border);align-items:flex-end}
.composer textarea{flex:1;resize:vertical;min-height:44px;max-height:180px;border:1px solid var(--border);background:var(--surface);color:var(--text);border-radius:var(--radius-sm);padding:9px 11px;font:inherit}
.composer textarea:focus{outline:0;border-color:var(--ink)}
.cmds td,.cmds th{padding:9px 12px 9px 0}
.fgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px;padding:18px 22px 6px}
.fld label{display:block;font-size:12px;color:var(--muted);margin-bottom:4px;font-weight:600;text-transform:none;letter-spacing:.07em}
.fld select,.fld input[type=text],.fld input[type=number]{width:100%;border:1px solid var(--border);background:var(--surface);color:var(--text);border-radius:var(--radius-sm);padding:8px 10px;font:inherit}
.fld select:focus,.fld input:focus{outline:0;border-color:var(--ink)}
.fld .hint{font-size:13px;color:var(--muted);margin-top:4px}
.fld.wide{grid-column:1/-1}
.fld.check label{display:flex;gap:8px;align-items:center;font-size:14px;color:var(--text);font-weight:500;text-transform:none;letter-spacing:0}
.startnote{margin:10px 22px 0;padding:9px 12px;border-left:3px solid var(--warn);background:var(--warn-soft);font-size:14px}
.result{margin:12px 22px 0;padding:11px 14px;border-left:3px solid var(--border);background:var(--surface);font:13.5px/1.5 var(--mono);white-space:pre-wrap;word-break:break-word;max-height:300px;overflow:auto}
.result.ok{border-left-color:var(--ok)} .result.bad{border-left-color:var(--bad)}
.result.busy{border-left-color:var(--muted)}.result.busy b::before{content:"";display:inline-block;width:10px;height:10px;margin-right:8px;vertical-align:-1px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite}
.result b{font-family:var(--sans)}
.dlg-foot{display:flex;gap:10px;align-items:center;justify-content:flex-end;padding:12px 22px;border-top:1px solid var(--border);flex:none;background:var(--bg)}
.dlg-foot .ssum{margin:0 auto 0 0;flex:1;min-width:0;padding:6px 11px;font-size:13.5px}
.h2row{display:flex;align-items:baseline;gap:14px;margin-top:30px}.h2row h2{margin:0}.h2row .btn{margin:0;align-self:center}.h2row .muted{font-size:14px}
.nodebox{margin:4px 0 14px}.nodebox>summary,.opt>summary{cursor:pointer;color:var(--muted);font-size:13.5px}
.nodebox>summary:hover,.opt>summary:hover{color:var(--text)}
.opt{position:relative}.opt>div{position:absolute;right:0;z-index:2;display:flex;flex-direction:column;gap:10px;padding:12px 14px;margin-top:6px;background:var(--bg);border:1px solid var(--ink);border-radius:var(--radius-sm);min-width:230px}
/*tabs*/.choices{display:flex;gap:2px;padding:0 22px;border-bottom:1px solid var(--border);overflow-x:auto;flex:none}
/*tab*/.choice{border:0;background:transparent;padding:11px 14px 10px;border-bottom:2px solid transparent;margin-bottom:-1px;white-space:nowrap}
/*tabs*/.choice b{font-size:15px;font-weight:500;color:var(--muted)}.choice span{display:none}
/*tabs*/.choice:hover b{color:var(--text)}
/*tabs*/.choice[aria-pressed=true]{border-bottom-color:var(--accent)}.choice[aria-pressed=true] b{color:var(--ink);font-weight:600}
.startdesc{padding:10px 22px 0;color:var(--muted);font-size:14px;flex:none}
.dlgbody{flex:1;overflow:auto;padding-bottom:10px}
.sec{grid-column:1/-1;font:500 16px var(--serif);margin:14px 0 -4px;padding-top:12px;border-top:1px solid var(--border)}
.sec:first-child{border-top:0;margin-top:0;padding-top:0}
.sfields{padding:14px 22px 0;display:grid;grid-template-columns:1fr 1fr;gap:16px 22px}.sfields>.srow{grid-column:1/-1}.sfields>.srow.half{grid-column:auto}#f-resume{padding:0;display:flex;flex-direction:column;gap:16px}
@media(max-width:700px){.sfields{grid-template-columns:1fr}.sfields>.srow.half{grid-column:1/-1}}
.srow label.lbl{display:block;font-size:12px;color:var(--muted);margin-bottom:5px;font-weight:600;text-transform:none;letter-spacing:.07em}
.srow select,.srow input[type=number],.srow input[type=text]{border:1px solid var(--border);background:var(--surface);color:var(--text);border-radius:var(--radius-sm);padding:7px 10px;font:inherit}
.srow select{width:100%}.srow input[type=number]{width:90px}.srow input[type=text]{width:100%}
.srow select:focus,.srow input:focus{outline:0;border-color:var(--ink)}
.srow .sub{font-size:13.5px;color:var(--muted);margin-top:5px}
.tip{position:relative;display:inline-grid;place-items:center;width:15px;height:15px;margin-left:6px;border:1.5px solid currentColor;border-radius:50%;color:var(--muted);cursor:help;vertical-align:-2px;text-transform:none;letter-spacing:0;outline:none}
.tip>b{font:italic 700 11px/1 Georgia,serif}
.tip:hover,.tip:focus-visible{color:var(--accent)}
.tipbox{display:none;position:absolute;left:-10px;top:calc(100% + 8px);width:min(360px,72vw);padding:10px 12px;border-radius:0;background:var(--ink);color:var(--paper);font:400 13.5px/1.5 var(--sans);text-align:left;white-space:normal;z-index:80;box-shadow:var(--shadow-2)}
.tipbox .tp{display:block}.tipbox .tp+.tp{margin-top:6px}.tipbox code{background:rgba(255,255,255,.14);color:inherit}.tipbox b{color:inherit}
.tip:hover>.tipbox,.tip:focus>.tipbox{display:block}
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chipb{border:1px solid var(--border);background:transparent;border-radius:var(--radius-sm);padding:4px 11px;font-size:14px}
.chipb:hover{border-color:var(--ink)}
.chipb[aria-pressed=true]{background:var(--ink);color:var(--paper);border-color:var(--ink)}
.rlist{border:1px solid var(--border);border-radius:var(--radius-sm);max-height:210px;overflow:auto}
.ritem{display:flex;gap:10px;align-items:baseline;width:100%;text-align:left;border:0;border-bottom:1px solid var(--border);background:transparent;padding:8px 11px}
.ritem:last-child{border-bottom:0}
.ritem:hover{background:var(--surface)}
.ritem[aria-pressed=true]{background:var(--surface);box-shadow:inset 3px 0 0 var(--accent)}
.ritem b{font-weight:600}.ritem .m{margin-left:auto;font:13px var(--mono);color:var(--muted);white-space:nowrap}
.srow details summary{cursor:pointer;color:var(--muted);font-size:14px}
#f-setlist{max-height:340px;overflow:auto;border:1px solid var(--border);border-radius:var(--radius-sm);padding:4px 10px}
.setgroup{margin:10px 0}.settitle{font-size:13px;color:var(--muted);text-transform:none;letter-spacing:.04em;margin-bottom:4px}
.setrow{display:grid;grid-template-columns:minmax(150px,1fr) minmax(120px,1fr);gap:4px 12px;align-items:center;padding:5px 0;border-top:1px solid var(--border)}
.setrow .sub{grid-column:1/-1;margin:0}.setrow input,.setrow select{width:100%}
.srow details label{display:flex;gap:8px;align-items:center;margin-top:8px;font-size:14px}
.ssum{margin:14px 22px 0;padding:10px 13px;border-left:3px solid var(--ink);background:var(--surface);font-size:14px;min-height:20px}
.ssum.warn{border-left-color:var(--warn);background:var(--warn-soft)}
.ssum:empty{display:none}
.toast.busy::before{content:"";display:inline-block;width:11px;height:11px;margin-right:9px;vertical-align:-1px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
.toast{position:fixed;left:50%;top:78px;transform:translateX(-50%);z-index:20;background:var(--ink);color:var(--paper);padding:10px 18px;border-radius:var(--radius-sm);font-size:14.5px;box-shadow:4px 4px 0 rgba(31,28,23,.2)}
.job.flash{animation:fl 2.4s ease-out}@keyframes fl{0%{background:var(--warn-soft)}100%{background:transparent}}
.btn.confirm{background:var(--accent);border-color:var(--accent);color:#fff}
.attached{display:flex;flex-wrap:wrap;gap:8px;padding:10px 0 0;align-items:center}
.att{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--border);border-radius:var(--radius-sm);padding:3px 4px 3px 8px;font-size:13.5px;background:var(--surface)}
.att img{height:34px;width:34px;object-fit:cover;border-radius:0}
.att button{border:0;background:transparent;font-size:16px;line-height:1;padding:2px 6px;color:var(--muted)}
.att button:hover{color:var(--bad)}
.msg .files{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px}
.msg .files img{max-height:130px;max-width:200px;border-radius:0;border:1px solid rgba(255,255,255,.25)}
.msg .files span{font:13px var(--mono);opacity:.85;border:1px solid rgba(255,255,255,.35);padding:1px 7px;border-radius:0}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.linkbtn{border:0;background:transparent;color:var(--muted);font-size:13.5px;text-decoration:underline;text-underline-offset:3px;padding:2px 4px}.linkbtn:hover{color:var(--text)}
.intro{padding:11px 14px;background:var(--info-soft);border-radius:var(--radius-sm);font-size:14px;line-height:1.55}
dialog.small{width:min(640px,94vw);height:auto;max-height:86vh}
.gloss{margin:0}.gloss dt{font-weight:600;margin-top:14px}.gloss dd{margin:2px 0 0;color:var(--muted);line-height:1.55}
/* header: hover menus */
.gnav{display:flex;align-items:center;gap:2px;flex:none}
.gi{position:relative}
.gb{display:inline-flex;align-items:center;gap:6px;border:0;background:transparent;border-radius:0;padding:9px 13px;font-size:15px;font-weight:550;color:var(--muted);transition:background .14s,color .14s}
.gb svg{width:12px;height:12px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;transition:transform .18s;opacity:.7}
.gi:hover>.gb,.gi.open>.gb,.gb:focus-visible{color:var(--text);background:var(--surface-2)}
.gi.open>.gb svg{transform:rotate(180deg)}
.gp{position:absolute;left:-8px;top:100%;margin-top:10px;z-index:40;min-width:300px;padding:8px;display:flex;gap:6px;background:var(--surface);border:1px solid var(--border);border-radius:0;box-shadow:var(--shadow-2);
  opacity:0;visibility:hidden;transform:translateY(-4px);transition:opacity .15s,transform .15s,visibility 0s .15s}
.gp::before{content:"";position:absolute;left:0;right:0;top:-12px;height:12px}
.gi.open>.gp{opacity:1;visibility:visible;transform:none;transition:opacity .15s,transform .15s,visibility 0s}
.gi.right>.gp{left:auto;right:-8px}
.mcol{display:flex;flex-direction:column;min-width:270px;flex:1}
.agh{grid-column:1/-1;margin:14px 0 -4px;font-size:13px;font-weight:650;letter-spacing:.08em;text-transform:none;color:var(--muted)}
.agh:first-child{margin-top:0}
.mh{padding:8px 10px 4px;font-size:12px;font-weight:650;letter-spacing:.08em;text-transform:none;color:var(--muted)}
.mi{display:flex;align-items:center;gap:12px;width:100%;text-align:left;border:0;background:transparent;border-radius:0;padding:9px 10px;color:var(--text);transition:background .12s}
.mi:hover,.mi:focus-visible{background:var(--surface-2);outline:0}
.mi.off{opacity:.45;pointer-events:none}
.mi.mi-two{flex-direction:column;align-items:stretch;gap:8px}.mi-two .mi-main{display:flex;align-items:flex-start;gap:14px;color:inherit;text-decoration:none}.mi-two .mi-sub{margin-left:46px;font-size:14px;color:var(--accent,#21507a);text-decoration:underline}.mi-two .mi-sub.off{color:var(--muted,#888);text-decoration:none}
.mic{flex:none;width:38px;height:38px;border-radius:0;display:grid;place-items:center;background:var(--accent-soft);color:var(--accent)}
.mic svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
.mt{display:flex;flex-direction:column;min-width:0}.mt b{font-size:15px;font-weight:600;line-height:1.25}.mt span{font-size:13.5px;color:var(--muted);line-height:1.35;overflow:hidden;text-overflow:ellipsis}
.mnone{padding:8px 12px 10px;font-size:13.5px;color:var(--muted)}
.gcta{display:inline-flex;align-items:center;gap:7px;height:38px;padding:0 16px;border-radius:0;font-weight:600;font-size:14.5px;background:var(--ink);color:var(--paper);border:0;margin:0 6px 0 10px;flex:none;white-space:nowrap;transition:background .14s,transform .14s}
.gcta:hover{background:var(--accent);color:#fff}.gcta svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round}
.gb.ub{padding:5px 10px 5px 6px;gap:8px;color:var(--text);font-weight:600}.gp.acct{min-width:260px}.mu{padding:10px 12px 8px;border-bottom:1px solid var(--border);margin:-2px -2px 6px}.mu b{display:block;font-size:15px}.mu span{font-size:13.5px;color:var(--muted)}
.byepage{max-width:560px;margin:16vh auto 0;padding:32px;background:var(--surface);border:1px solid var(--border);border-radius:4px;text-align:left}
.byebrand{display:flex;align-items:center;font:600 15px/1 var(--sans);color:var(--text)}.byebrand svg.xlogo{height:34px;width:auto;display:block}
.byepage h1{margin:24px 0 8px;font:600 24px/1.25 var(--sans);color:var(--text)}.byepage p{margin:0;color:var(--muted);font-size:15px;line-height:1.6}
.byestep{margin:20px 0 24px;padding:16px;background:var(--bg);border:1px solid var(--border);border-radius:4px;display:grid;gap:8px;color:var(--muted);font-size:14px;line-height:1.5}
.byestep code{justify-self:start;padding:6px 10px;background:var(--surface);border:1px solid var(--border);border-radius:4px;font:14px/1.4 var(--mono);color:var(--text)}
.pslink.done{color:var(--ok)}
.av{width:26px;height:26px;border-radius:50%;display:inline-grid;place-items:center;background:var(--accent-soft);color:var(--accent-ink);font-size:13px;font-weight:700}
.pill.status{flex:none;box-sizing:border-box;height:32px;display:inline-flex;align-items:center;gap:7px;padding:0 12px;border:1px solid var(--border);border-radius:999px;background:var(--surface)}
section,details.more,#chat-live,#cmpsec,#modsec{scroll-margin-top:84px}
/* the top bar holds the logo, seven menus, the account, the status and the theme button: as wide as the page (edges line up), tighter on
   mid-size screens, so that it always fits the window without a sideways scroll */
@media (max-width:1320px){
  .gb{padding:9px 9px}.gi.here>.gb::after{left:9px;right:9px}
  .brand small{display:none}
  #updated{display:none}.pill.status{width:32px;padding:0;justify-content:center}
}
@media (max-width:1060px){
  .top .wrap{display:flex;flex-wrap:wrap;height:auto;padding-top:8px;padding-bottom:8px;row-gap:4px}.tright{margin-left:auto}
  .gnav{order:5;width:100%;overflow-x:auto}.gp{position:fixed;left:12px;right:12px;top:118px;flex-direction:column;max-height:70vh;overflow:auto}.gi.right>.gp{left:12px;right:12px}
  #updated{display:none}
}
/* pages */
.phead{padding:30px 0 4px}.phead h1{margin:0;font:650 29px/1.15 var(--sans);letter-spacing:-.02em}.phead p{margin:7px 0 0;color:var(--muted);font-size:15.5px;max-width:72ch}
.agrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(236px,1fr));gap:14px;margin:20px 0 10px}
.mi.acard{align-items:flex-start;gap:14px;padding:16px;border:1px solid var(--border);border-radius:0;background:var(--surface);box-shadow:var(--shadow-1);transition:border-color .14s,box-shadow .14s,transform .14s}
.mi.acard:hover,.mi.acard:focus-visible{border-color:var(--border-strong);box-shadow:var(--shadow-2);background:var(--surface)}
.mi.acard .mt span{white-space:normal}.mi.acard .mt b{font-size:16px}
.sumtile .ring{display:flex;align-items:center;gap:12px}.sumtile .ring svg{flex:none}.sumtile .ring small{display:block;line-height:1.35}
.pathpop{position:absolute;z-index:60;max-height:260px;overflow:auto;background:var(--surface);border:1px solid var(--border);border-radius:0;box-shadow:var(--shadow-2);padding:4px;font:14px var(--mono)}
.pathpop .po{padding:6px 10px;border-radius:0;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--muted)}.pathpop .po b{color:var(--text);font-weight:600}
.pathpop .po:hover,.pathpop .po.on{background:var(--hover,rgba(0,0,0,.06));color:var(--text)}
.sumrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0 4px}
.sumtile{display:flex;flex-direction:column;gap:2px;text-align:left;border:1px solid var(--border);border-radius:0;background:var(--surface);padding:14px 16px;box-shadow:var(--shadow-1);transition:border-color .14s,transform .14s}
.sumtile:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.sumtile .k{font-size:12.5px;font-weight:650;letter-spacing:.08em;text-transform:none;color:var(--muted)}.sumtile .v{font:650 27px/1.2 var(--sans);letter-spacing:-.02em}.sumtile .v small{font-size:13.5px;font-weight:500;color:var(--muted);letter-spacing:0}
.gb{position:relative}
.gi.here>.gb{color:var(--text)}.gi.here>.gb::after{content:"";position:absolute;left:13px;right:13px;bottom:3px;height:2px;border-radius:0;background:var(--accent)}
.only-touch{display:none}@media (hover:none) and (pointer:coarse){.only-touch{display:flex}}
#cmpempty{margin-top:14px}
/* polish: focus, motion, small screens */
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
input:focus-visible,select:focus-visible,textarea:focus-visible{outline:0;box-shadow:var(--ring)}
.srow select:focus,.srow input:focus,.composer textarea:focus,.tools input:focus{border-color:var(--accent);box-shadow:var(--ring)}
.chipb{border-color:var(--border-strong);transition:background .12s,border-color .12s}
.chipb:hover{border-color:var(--text)}
.ritem{border-radius:var(--radius-sm)}
.toast{border-radius:var(--radius-sm);box-shadow:var(--shadow-2)}
.skeleton{border-radius:var(--radius);animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{opacity:.55}}
.h2row{align-items:center}
@media (max-width:640px){.wrap{padding:0 14px}.top .wrap{height:auto;min-height:56px;flex-wrap:wrap;padding-top:8px;padding-bottom:8px}.card{padding:0 14px}#updated{width:auto}}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
/* Carbon: buttons are filled blue rectangles, inputs sit on a bottom rule */
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
.btn.primary:hover{background:var(--accent-ink)}
:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}

/* ---- Carbon UI shell (g100 header, full-width content) ---- */
body{font:15px/1.43 var(--sans);letter-spacing:.16px}
.wrap{max-width:none;margin:0;padding:0 32px}
.top{background:#161616;color:#f4f4f4;border-bottom:1px solid #393939}
.top .wrap{display:flex;align-items:stretch;height:48px;padding:0;column-gap:0}
.brand{display:flex;align-items:center;gap:10px;padding:0 32px 0 16px;border-right:1px solid #393939;height:48px}
.brand .pname{font:400 15px/1 var(--sans);color:#f4f4f4;letter-spacing:.1px;white-space:nowrap}
.brand .pname b{font-weight:600}
.brand small{display:inline;margin:0;color:#8d8d8d;font-size:13px;font-weight:400;letter-spacing:.32px}
.top .gnav{display:flex;align-items:stretch;height:48px}
.top .gi{display:flex}
.gb{height:48px;padding:0 16px;font-size:15px;font-weight:400;color:#c6c6c6;letter-spacing:.16px}
.gi:hover>.gb,.gi.open>.gb,.gb:focus-visible{background:#353535;color:#f4f4f4}
.gi.here>.gb{color:#f4f4f4;background:#262626}
.gi.here>.gb::after{left:0;right:0;bottom:0;height:3px;background:#0f62fe}
.gb svg{opacity:.8}
.tright{margin-left:auto;display:flex;align-items:stretch;gap:0}
.tright>*{border-left:1px solid #393939}
.gb.ub{height:48px;padding:0 16px;color:#f4f4f4;font-weight:400}
.pill.status{height:48px;border:0;border-left:1px solid #393939;border-radius:0;background:transparent;color:#c6c6c6;padding:0 16px;font-size:13px}
.dot{box-shadow:none;border-radius:0;width:8px;height:8px}
.icon-btn{width:48px;height:48px;border:0;border-left:1px solid #393939;background:transparent;color:#c6c6c6}
.icon-btn:hover{background:#353535;color:#f4f4f4}
.gpuw{display:flex}
.gp{margin-top:0;left:0;padding:0;background:#262626;border:0;color:#f4f4f4;box-shadow:0 2px 6px rgba(0,0,0,.3);transform:none}
.gi.right>.gp{right:0}
.gp .mi{color:#f4f4f4;padding:12px 16px;border-bottom:1px solid #393939}
.gp .mi:hover,.gp .mi:focus-visible{background:#353535}
.gp .mt span{color:#a8a8a8}
.gp .mic{display:none}
.gp .mh{color:#a8a8a8;padding:12px 16px 6px}
.gp .mnone{color:#a8a8a8}
.mh,.agh,.sumtile .k{text-transform:none;letter-spacing:.32px;font-size:13px;font-weight:400}
.mu{border-color:#393939}
/* page header: white band with breadcrumb */
.phead{margin:0 -32px 24px;padding:16px 32px 24px;background:var(--surface);border-bottom:1px solid var(--border)}
.phead h1{font:400 29px/1.29 var(--sans);letter-spacing:0;margin:6px 0 0}
.phead p{font-size:15px;color:var(--muted);margin:8px 0 0;max-width:80ch}
.phead::before{display:block;font-size:13px;letter-spacing:.32px;color:var(--accent)}
.view[data-view=train] .phead::before{content:"ExaAI  /  Training"}
.view[data-view=serve] .phead::before{content:"ExaAI  /  Inference"}
.view[data-view=access] .phead::before{content:"ExaAI  /  API access"}
.view[data-view=evaluate] .phead::before{content:"ExaAI  /  Evaluation"}
.view[data-view=registry] .phead::before{content:"ExaAI  /  Models"}
.view[data-view=datasets] .phead::before{content:"ExaAI  /  Datasets"}
.view[data-view=cluster] .phead::before{content:"ExaAI  /  Cluster"}
.view[data-view=mlflow] .phead::before{content:"ExaAI  /  MLflow"}
.view[data-view=overview] .phead::before{content:"ExaAI  /  Home"}
/* metric strip: one bordered band split by 1px rules */
.sumrow{gap:1px;background:var(--border);border:1px solid var(--border);margin:0 0 32px}
.sumtile{border:0;background:var(--surface);padding:16px;box-shadow:none}
.sumtile:hover{transform:none;background:#e8e8e8}
.sumtile .k{color:var(--muted)}
.sumtile .v{font:300 33px/1.25 var(--sans);letter-spacing:0;margin-top:8px}
/* clickable tiles: no icon chips, arrow at bottom right */
.agrid{gap:1px;background:var(--border);border:1px solid var(--border);margin:0 0 32px}
.mi.acard{position:relative;border:0;background:var(--surface);padding:16px 16px 40px;box-shadow:none;min-height:120px}
.mi.acard:hover,.mi.acard:focus-visible{background:#e8e8e8;box-shadow:none}
.mi.acard .mic{display:none}
.mi.acard .mt b{font-size:17px;font-weight:400;color:var(--text)}
.mi.acard .mt span{margin-top:4px;font-size:13px;letter-spacing:.32px}
.mi.acard::after{content:"\2192";position:absolute;right:16px;bottom:12px;font-size:19px;color:var(--accent)}
.mi-two .mi-sub{margin-left:0}
.agh{margin:24px 0 8px;color:var(--text);font-weight:600;font-size:15px;grid-column:1/-1;background:var(--bg)}
/* type */
h2{font:400 21px/1.4 var(--sans);margin:32px 0 12px}
.job-name{font:400 21px/1.4 var(--sans)}
.card{box-shadow:none}
.badge{background:transparent!important;padding:0;font-weight:400;font-size:13px;letter-spacing:.32px}
.badge::before{border-radius:0;width:8px;height:8px}
th{background:var(--surface-2);font-weight:600;font-size:13px;letter-spacing:.32px;text-transform:none!important;color:var(--text)}
.btn{min-height:32px;padding:0 16px;font-weight:400;letter-spacing:.16px}
footer{margin-top:48px;font-size:13px}
:root[data-theme="dark"] .sumtile:hover,:root[data-theme="dark"] .mi.acard:hover{background:#393939}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]) .sumtile:hover,:root:not([data-theme="light"]) .mi.acard:hover{background:#393939}}
@media (max-width:980px){.brand small{display:none}.top .wrap{height:auto;flex-wrap:wrap}.top .gnav#gnav{order:5;width:100%;overflow-x:auto;border-top:1px solid #393939}}
.brand .pname,.brand .pname b{display:inline}
.agrid,.sumrow{background:none;border:0}
.mi.acard,.sumtile{box-shadow:0 0 0 1px var(--border)!important}
.agh{background:none}
.brand .pname b{color:#f4f4f4;margin-left:4px}
/* ===== Console shell (same design as design/console/index.html) ===== */
:root{
  --l1:#fff;--l2:#f4f4f4;--l3:#e8e8e8;--hov:#e8e8e8;--sel:#e0e0e0;--bd:#e0e0e0;--bds:#8d8d8d;--bdi:#c6c6c6;
  --tx:#161616;--tx2:#525252;--tx3:#6f6f6f;--ac:#0f62fe;--acs:#d0e2ff;--link:#0f62fe;
  --okc:#24a148;--badc:#da1e28;--badbg:#fff1f1;--th:#e0e0e0;--overlay:rgba(22,22,22,.5);
  --c1:#0f62fe;--c2:#9f1853;
  --h0:#edf5ff;--h1:#d0e2ff;--h2:#a6c8ff;--h3:#78a9ff;--h4:#4589ff;--h5:#0f62fe;--h6:#0043ce;--h7:#002d9c;
  --fast:110ms;--mod:240ms;--slow:400ms;--std:cubic-bezier(.2,0,.38,.9);--in:cubic-bezier(0,0,.38,.9);--out:cubic-bezier(.2,0,1,.9);
  color-scheme:light}
:root[data-theme=dark]{
  --l1:#262626;--l2:#393939;--l3:#393939;--hov:#333;--sel:#393939;--bd:#393939;--bds:#6f6f6f;--bdi:#525252;
  --tx:#f4f4f4;--tx2:#c6c6c6;--tx3:#a8a8a8;--ac:#4589ff;--acs:#001d6c;--link:#78a9ff;
  --okc:#42be65;--badc:#fa4d56;--badbg:#2d1b1d;--th:#393939;--overlay:rgba(0,0,0,.6);
  --c1:#4589ff;--c2:#ee5396;
  --h0:#1c1c1c;--h1:#001141;--h2:#001d6c;--h3:#002d9c;--h4:#0043ce;--h5:#0f62fe;--h6:#4589ff;--h7:#a6c8ff;color-scheme:dark}
html,body{height:100%}
body{font:15px/21px var(--sans);letter-spacing:.16px;font-feature-settings:"tnum";display:grid;grid-template:48px 1fr/auto minmax(0,1fr);overflow:hidden;min-width:1024px}
:focus-visible{outline:2px solid var(--ac);outline-offset:-2px}
.ic{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.25;stroke-linecap:square;vertical-align:middle}
.copied{justify-content:center;color:var(--ok)!important}.copied .ic{stroke-width:2;margin:0}
/* the tick of a copy that worked, with a short sparkle around it */
.tkw{position:relative;display:inline-grid;place-items:center}
.tkw>.ic{animation:tkpop .35s cubic-bezier(.2,1.6,.4,1) both;stroke-width:2;color:var(--ok)}
.spk{position:absolute;left:50%;top:50%;width:0;height:0;pointer-events:none}
.spk i{position:absolute;left:-2px;top:-2px;width:4px;height:4px;border-radius:50%;background:var(--ok);opacity:0;animation:spk .6s ease-out .05s both}
.spk i:nth-child(2n){background:#f1c21b;width:3px;height:3px}
.spk i:nth-child(1){--a:0deg}.spk i:nth-child(2){--a:60deg}.spk i:nth-child(3){--a:120deg}.spk i:nth-child(4){--a:180deg}.spk i:nth-child(5){--a:240deg}.spk i:nth-child(6){--a:300deg}
@keyframes spk{0%{opacity:1;transform:rotate(var(--a)) translateX(4px) scale(1)}100%{opacity:0;transform:rotate(var(--a)) translateX(14px) scale(.4)}}
@keyframes tkpop{0%{transform:scale(.3);opacity:0}100%{transform:scale(1);opacity:1}}
html.calm .spk{display:none}html.calm .tkw>.ic{animation:none}
@media (prefers-reduced-motion:reduce){.spk{display:none}.tkw>.ic{animation:none}}
.pop .acct .arow>.acp.done{opacity:1;color:var(--ok);display:flex;align-items:center;gap:6px}
.acct .acl{font-size:13px;font-weight:500}
.ic.f{fill:currentColor;stroke:none}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.tag{display:inline-flex;align-items:center;height:18px;padding:0 8px;font-size:13px;letter-spacing:.32px;border-radius:9px;background:var(--l3);color:var(--tx2);vertical-align:1px;font-weight:400}
@keyframes cfade{from{opacity:0;transform:translateY(4px)}}
@keyframes cgrow{from{transform:scaleX(0)}}
@keyframes cfadeonly{from{opacity:0}}

/* header (always g100) */
header.shell{grid-column:1/-1;grid-row:1;min-width:0;display:flex;align-items:stretch;background:#161616;color:#c6c6c6;border-bottom:1px solid #393939;position:relative;z-index:30}
.hbtn{display:grid;place-items:center;width:48px;height:48px;border:0;background:none;color:#c6c6c6;position:relative;transition:background-color var(--fast) var(--std),color var(--fast) var(--std)}
.hbtn:hover{background:#353535;color:#f4f4f4}
.hbtn .ic,.hbtn>svg{width:20px;height:20px}
#navbtn{display:none}
.prod{display:flex;align-items:center;padding:0 16px;width:var(--navw,208px);color:#f4f4f4;white-space:nowrap;border-right:1px solid #393939}
.prod b{font-weight:600;margin-left:4px}
.prod svg{width:24px;height:24px;margin-right:10px;flex:none}
.search{flex:0 1 560px;display:flex;align-items:center;gap:12px;padding:0 16px;color:#a8a8a8;transition:background-color var(--fast) var(--std)}
.search:focus-within{background:#262626}
.search input{all:unset;flex:1;color:#f4f4f4;font-size:15px;min-width:0}
.search input::placeholder{color:#8d8d8d}
.search,.search *{cursor:text}
.cmdl{display:flex;align-items:center;gap:8px;margin-top:8px;min-width:0;white-space:normal}.cmdl .cmdh{font-size:13px;color:var(--tx3);flex:none}
.cmdl code{flex:1;min-width:0;font:13px/1.5 var(--mono);background:var(--l2,rgba(141,141,141,.12));padding:4px 8px;overflow-x:auto;white-space:nowrap}
.prsn{max-height:45vh;overflow:auto;flex:none}
.tlbar{display:flex;height:12px;gap:2px;margin:4px 0 8px}.tlbar i{display:block;min-width:2px;border-radius:2px}
.tlq{background:#a8a8a8}.tls{background:#a6c8ff}.tlt{background:#0f62fe}.tlw{background:#6f6f6f}
.tllegend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:14px;color:var(--tx2)}.tllegend span{display:inline-flex;align-items:center;gap:6px}.tllegend i{width:10px;height:10px;border-radius:2px;display:inline-block}.tllegend b{font-weight:600;color:var(--tx)}
ol.tl{list-style:none;margin:0;padding:0}ol.tl li{display:grid;grid-template-columns:64px 1fr;gap:12px;position:relative;padding:0 0 14px}
ol.tl li::before{content:"";position:absolute;left:71px;top:7px;width:7px;height:7px;border-radius:50%;background:var(--tx3)}
ol.tl li::after{content:"";position:absolute;left:74px;top:16px;bottom:0;width:1px;background:var(--bd)}ol.tl li:last-child::after{display:none}
ol.tl li>div{padding-left:18px;font-size:15px;min-width:0;overflow-wrap:anywhere}.tltime{font-size:13px;color:var(--tx3);padding-top:2px;white-space:nowrap}
ol.tl .tlg{display:block;font-size:13px;color:var(--tx3);margin-top:2px}ol.tl li.long .tlg{color:var(--tx);font-weight:600}
ol.tl li.bad::before{background:var(--badc)}ol.tl li.now::before{background:#0f62fe;box-shadow:0 0 0 3px rgba(15,98,254,.2)}.tlnote{font-size:14px;margin-top:4px}
.evid{margin:12px 24px 0;padding:12px 16px;border:1px solid var(--bd);border-radius:var(--r);background:var(--l1)}
dd .cmdl{flex-wrap:wrap;align-items:flex-start;margin-top:0}dd .cmdl code{flex:1 1 100%;white-space:pre-wrap;word-break:break-all;overflow:visible}dd{min-width:0}.evid h4{margin:0 0 8px;font-size:15px;font-weight:600}.evid h4 code{font-size:13px;white-space:nowrap}
.evid p{margin:4px 0 6px;font-size:15px}.evf{margin-bottom:10px}.evl{display:flex;gap:8px;align-items:baseline;min-width:0}
.evl .linkbtn{flex:none;font-size:13px;padding:0}.evl code{font:13px var(--mono);color:var(--tx2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.logx{margin:6px 0 8px;max-height:280px;overflow:auto;font:13px/1.5 var(--mono);background:var(--l2,rgba(141,141,141,.12));padding:6px 0}
.logx span{display:block;padding:0 8px;white-space:pre}.logx span.hit{background:rgba(218,30,40,.14)}.logx i{font-style:normal;color:var(--tx3);display:inline-block;width:5.5ch;text-align:right;margin-right:12px;user-select:none}
.search kbd{font:13px var(--mono);border:1px solid #525252;padding:0 5px;color:#a8a8a8}
.hr{margin-left:auto;display:flex;align-items:stretch}
.cstat{display:flex;align-items:center;gap:8px;padding:0 16px;font-size:13px;letter-spacing:.32px;border:0;border-left:1px solid #393939;white-space:nowrap;background:none;color:#c6c6c6}
.cstat:hover{background:#353535;color:#f4f4f4}
.cstat .cicon{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.2;stroke-linecap:round;flex:none}
.badge-n{position:absolute;top:10px;right:10px;width:8px;height:8px;border-radius:50%;background:#fa4d56;box-shadow:0 0 0 2px #161616}
.avatar{width:24px;height:24px;display:grid;place-items:center;background:#4589ff;color:#161616;font-weight:600;font-size:13px}
.gpuw{display:flex}.gpuw .gpupop{top:48px;margin-top:0;color:var(--tx)}

/* side nav */
#sidenav{grid-column:1;grid-row:2;width:var(--navw,208px);background:var(--l1);border-right:1px solid var(--bd);overflow:auto;display:flex;flex-direction:column;padding:8px 0 0;z-index:20}
.ngh{display:flex;align-items:center;gap:16px;width:100%;height:32px;padding:0 16px;border:0;background:none;color:var(--tx);font-weight:600;text-align:left}
.ngh:hover{background:var(--hov)}
.ngh .chev{margin-left:auto;transition:transform var(--mod) var(--std)}
.ng.closed .chev{transform:rotate(-90deg)}
.items{display:grid;grid-template-rows:1fr;transition:grid-template-rows var(--mod) var(--std)}
.items>div{overflow:hidden;min-height:0}
.ng.closed .items{grid-template-rows:0fr}
.ni{display:flex;align-items:center;gap:8px;width:100%;height:32px;padding:0 16px 0 45px;color:var(--tx2);border:0;border-left:3px solid transparent;background:none;text-align:left}
.ni:hover{background:var(--hov);color:var(--tx)}
.ni.on{background:var(--sel);color:var(--tx);font-weight:600;border-left-color:var(--ac)}
.ni .tag{margin-left:auto;flex:none}
.ni{white-space:nowrap}
.ni.topi{padding-left:13px;gap:16px;color:var(--tx)}
.nsep{height:1px;background:var(--bd);margin:8px 16px}
.nfoot{margin-top:auto;padding:12px 16px;font-size:13px;letter-spacing:.32px;color:var(--tx3);border-top:1px solid var(--bd);line-height:18px}
.nfoot a{color:var(--link)}
.nfoot .live{display:flex;align-items:center;gap:6px;margin-bottom:4px}
.scrim{position:fixed;inset:48px 0 0;background:var(--overlay);z-index:15;opacity:0;visibility:hidden;transition:opacity var(--mod) var(--std),visibility 0s var(--mod)}

/* main */
main{grid-column:2;grid-row:2;position:relative;min-width:0;min-height:0;overflow:hidden;padding:0}
.content{height:100%;overflow:auto;min-width:0;container-type:inline-size;container-name:content}
.inner{padding:24px 32px 64px}
.crumb{font-size:13px;letter-spacing:.32px;color:var(--tx2);display:flex;gap:8px}.crumb a{color:var(--link)}
.ph{display:flex;align-items:flex-end;gap:24px;margin:8px 0 32px;flex-wrap:wrap}
.ph h1,.phead h1{margin:0;font:300 33px/41px var(--sans);letter-spacing:0}
.ph .meta{display:block;margin:4px 0 0;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.ph .meta b{font-weight:400;color:var(--tx)}
.ph .acts{margin-left:auto;display:flex;gap:1px}
.phead{margin:8px 0 32px}.phead p{margin:4px 0 0;font-size:13px;letter-spacing:.32px;color:var(--tx2)}

/* buttons of the shell */
.xbtn{display:inline-flex;align-items:center;justify-content:space-between;gap:32px;height:48px;min-width:160px;padding:0 16px;border:0;text-align:left;background:#0f62fe;color:#fff;white-space:nowrap;transition:background-color var(--fast) var(--std)}
.xbtn:hover{background:#0050e6}.xbtn:active{background:#002d9c}
.xbtn.x2{background:#393939}.xbtn.x2:hover{background:#4c4c4c}
.xbtn.ghost{background:none;color:var(--link);min-width:0;gap:8px}.xbtn.ghost:hover{background:var(--hov)}
.xbtn.danger{background:#da1e28}.xbtn.danger:hover{background:#b81921}
.xbtn.danger.confirm{background:#750e13}
.xbtn.md{height:40px}.xbtn.sm{height:32px;min-width:0;gap:8px}
.xbtn:disabled,.xbtn[aria-disabled=true]{background:#c6c6c6;color:#8d8d8d;cursor:default}
.xbtn .chev{transition:transform var(--mod) var(--std)}.xbtn[aria-expanded=true] .chev{transform:rotate(180deg)}
.ibtn{display:grid;place-items:center;width:48px;height:48px;border:0;background:none;color:var(--tx);transition:background-color var(--fast) var(--std)}
.ibtn:hover{background:var(--hov)}

/* inline notification */
.xnote{display:grid;grid-template-rows:1fr;transition:grid-template-rows var(--mod) var(--std),opacity var(--mod) var(--std);margin-bottom:32px}
.xnote>div{overflow:hidden;min-height:0}
.xnote.gone{grid-template-rows:0fr;opacity:0;margin-bottom:0}
.xnote .box{display:flex;align-items:flex-start;gap:16px;background:var(--badbg);border-left:3px solid var(--badc);padding:14px 0 14px 13px;box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--badc) 30%,transparent)}
.xnote.warn .box{background:var(--warn-soft);border-left-color:#f1c21b;box-shadow:none}
.xnote .ic{color:var(--badc);width:20px;height:20px}
.xnote .t{flex:1;overflow-wrap:anywhere}.xnote .t b{font-weight:600;margin-right:6px}
.xnote .xbtn.ghost{height:32px;margin-top:-6px}
.xnote .ibtn{width:32px;height:32px;margin:-6px 8px 0 0}

/* overview strip */
.overview{display:grid;grid-template-columns:repeat(4,minmax(140px,1fr)) minmax(340px,1.6fr);gap:1px;background:var(--bd);border:1px solid var(--bd);margin-bottom:32px}
.kpi{background:var(--l1);padding:16px;display:flex;flex-direction:column;min-height:128px;border:0;text-align:left;color:var(--tx)}
.kpi span{font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.kpi b{font:300 33px/41px var(--sans);margin-top:8px}
.kpi b small{font-size:15px;color:var(--tx2);font-weight:400;letter-spacing:.16px}
.kpi .sub{margin-top:auto;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.kpi .sub a{color:var(--link)}
.meter{height:8px;background:var(--l3);margin:8px 0 8px;overflow:hidden}
.meter i,.pbar i{display:block;height:100%;background:var(--ac);transform-origin:left;animation:cgrow var(--slow) var(--in) both;transition:width var(--slow) var(--std)}
.cnodes{min-width:0;overflow:hidden;background:var(--l1);padding:16px;display:flex;flex-direction:column;gap:10px}
.cnodes .hd{display:flex;justify-content:space-between;align-items:baseline;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.cnodes .hd b{font-weight:400;color:var(--tx2)}
.cnodes .hd span{white-space:nowrap;margin-right:12px}.cnodes .hd b{text-align:right}
.card.ftb{margin-bottom:16px;padding:0}
#gres{position:fixed;z-index:60;background:var(--l1);border:1px solid var(--bd);border-radius:var(--rs);box-shadow:0 6px 16px rgba(0,0,0,.08),0 3px 6px -4px rgba(0,0,0,.12);max-height:70vh;overflow:auto;padding:4px 0}
#gres .gh{padding:8px 16px 4px;font-size:13px;color:var(--tx3)}
#gres button{display:flex;align-items:baseline;gap:10px;width:100%;border:0;background:none;text-align:left;padding:8px 16px;color:var(--tx);cursor:pointer;min-width:0}
#gres button:hover,#gres button.on{background:var(--hov)}
#gres button b{font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
#gres button span{color:var(--tx3);font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-left:auto;flex-shrink:0;max-width:55%}
#gres .gnone{padding:12px 16px;color:var(--tx3)}
[id^=pg-] .pg{padding:0;height:56px}[id^=pg-] .pg>span:first-child{padding-left:0}.ftb .tb{padding:12px 16px}
.noteic{display:inline-flex;vertical-align:-2px;margin-left:4px;color:var(--muted,#6f6f6f);cursor:help}.noteic svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round}
.ngrid{display:grid;grid-template-columns:repeat(16,14px);gap:3px}.ngrid.dense .nd{border-radius:1px}
.nd{aspect-ratio:1;background:var(--l1);box-shadow:inset 0 0 0 1px var(--bdi);animation:cfadeonly var(--slow) var(--std) both}
.nd.me{background:var(--ac);box-shadow:none}.nd.other{background:var(--bds);box-shadow:none}
.nd.held{background:var(--l1);box-shadow:inset 0 0 0 2px var(--bds)}
.nd.down{background:repeating-linear-gradient(135deg,var(--badc) 0 2px,transparent 2px 5px);box-shadow:inset 0 0 0 1px var(--badc)}
.nd:hover{outline:2px solid var(--tx);outline-offset:1px}
.lg{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.lg span{display:inline-flex;align-items:center;gap:6px}.lg i{width:10px;height:10px;display:inline-block}
.lg b{font-weight:400;color:var(--tx);font-family:var(--mono)}

/* data table */
.dt{background:var(--l1)}
.tw{overflow-x:auto}
.dth{display:flex;align-items:baseline;gap:12px;padding:16px}
.dth h2{margin:0;font:400 21px/29px var(--sans)}
.dth span{font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.tb{display:flex;align-items:stretch;height:48px;position:relative;overflow:hidden}
.sbox{flex:1;display:flex;align-items:center;gap:12px;padding:0 16px;border-bottom:1px solid var(--bds);background:var(--l2);min-width:0}
.sbox:focus-within{outline:2px solid var(--ac);outline-offset:-2px}
.sbox input{all:unset;flex:1;min-width:0}
.sbox input::placeholder{color:var(--tx3)}
.tabs,.ptabs{display:flex;position:relative}
.tabs button,.ptabs button{border:0;background:none;padding:0 16px;color:var(--tx2);white-space:nowrap;transition:color var(--fast) var(--std),background-color var(--fast) var(--std)}
.tabs button{box-shadow:inset 0 -2px 0 var(--bd)}
.tabs button:hover,.ptabs button:hover{color:var(--tx);background:var(--hov)}
.tabs button.on,.ptabs button.on{color:var(--tx);font-weight:600}
.tabs button .n{font-family:var(--mono);font-size:13px;margin-left:6px;color:var(--tx3);font-weight:400}
.cink{position:absolute;left:0;bottom:0;height:3px;width:0;background:var(--ac);transition:transform var(--mod) var(--std),width var(--mod) var(--std);pointer-events:none}
.ddb{display:flex;align-items:center;gap:8px;border:0;background:none;padding:0 16px;color:var(--tx);transition:background-color var(--fast) var(--std)}
.ddb:hover{background:var(--hov)}
.ddb .chev{transition:transform var(--mod) var(--std)}.ddb[aria-expanded=true] .chev{transform:rotate(180deg)}
.batch{position:absolute;inset:0;display:flex;align-items:center;background:var(--ac);color:#fff;z-index:2;transform:translateY(-100%);visibility:hidden;transition:transform var(--mod) var(--std),visibility 0s var(--mod)}
.batch.on{transform:none;visibility:visible;transition:transform var(--mod) var(--in),visibility 0s}
.batch .cnt{padding:0 16px;flex:1}
.batch button{height:48px;border:0;background:none;color:#fff;padding:0 16px;display:flex;align-items:center;gap:8px}
.batch button:hover{background:#0353e9}
.batch .sep{width:1px;height:16px;background:rgba(255,255,255,.5)}
.dt table{width:100%;border-collapse:collapse}
.dt th{background:var(--th);text-align:left;font-weight:600;height:48px;padding:0 16px;white-space:nowrap;color:var(--tx);font-size:15px;letter-spacing:.16px;border:0}
.dt th.sortable{cursor:pointer;user-select:none}
.dt th.sortable:hover{background:var(--bdi)}
:root[data-theme=dark] .dt th.sortable:hover{background:#4c4c4c}
.dt th .sa{opacity:0;margin-left:8px;transition:opacity var(--fast) var(--std),transform var(--mod) var(--std)}
.dt th.sortable:hover .sa,.dt th[aria-sort] .sa{opacity:1}
.dt th[aria-sort=descending] .sa{transform:rotate(180deg)}
.dt td{height:56px;padding:0 16px;border:0;border-top:1px solid var(--bd);white-space:nowrap;color:var(--tx2);transition:background-color var(--fast) var(--std),color var(--fast) var(--std),box-shadow var(--fast) var(--std)}
.dt th.r,.dt td.r{text-align:right}
.dt th.cb,.dt td.cb{width:48px;padding:0 0 0 16px}
.dt th.ov,.dt td.ov{width:48px;padding:0}
.dt tbody tr{cursor:pointer}
.dt tbody tr.in{animation:cfade var(--mod) var(--in) both}
.dt tbody tr:hover td{background:var(--hov);color:var(--tx)}
.dt tbody tr.on td{background:var(--sel);color:var(--tx)}
.dt tbody tr.on td:first-child{box-shadow:inset 3px 0 0 var(--ac)}
.dt td .nm{color:var(--tx);display:block;line-height:20px}
.dt td .sb,.sb{display:block;max-width:260px;overflow:hidden;text-overflow:ellipsis;font-size:13px;letter-spacing:.32px;color:var(--tx3);line-height:16px}
.dt input[type=checkbox]{appearance:none;width:16px;height:16px;margin:0;border:1px solid var(--tx);display:grid;place-items:center;cursor:pointer;vertical-align:middle;background:transparent}
.dt input[type=checkbox]:checked,.dt input[type=checkbox]:indeterminate{background:var(--tx);border-color:var(--tx)}
.dt input[type=checkbox]:checked::after{content:"";width:8px;height:4px;border:solid var(--l1);border-width:0 0 2px 2px;transform:rotate(-45deg) translate(1px,-1px)}
.dt input[type=checkbox]:indeterminate::after{content:"";width:8px;height:2px;background:var(--l1)}
.dt input[type=checkbox]:disabled{opacity:.3;cursor:default}
.st{display:inline-flex;align-items:center;gap:8px;color:var(--tx);vertical-align:middle;line-height:20px}
.st svg{width:16px;height:16px;flex:none}
.prog{display:flex;align-items:center;gap:12px}.prog .meter{width:64px;height:4px;margin:0}
.prog .ell{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.jsm{display:inline-flex;gap:2px;flex:none}.jsm i{width:10px;height:4px;border-radius:2px;background:var(--l3,#e0e0e0)}.jsm i.d{background:#0f62fe}
.jsm i.c{background:#0f62fe;animation:jspulse 1.4s ease-in-out infinite}
@keyframes jspulse{0%,100%{opacity:1}50%{opacity:.35}}
ol.jsb{list-style:none;display:flex;margin:0;padding:0}ol.jsb li{flex:1;position:relative;padding-top:18px;font-size:14px;color:var(--tx3);min-width:0}
ol.jsb li i{position:absolute;top:2px;left:0;width:12px;height:12px;border-radius:50%;border:2px solid var(--bdi,#8d8d8d);background:var(--l1);box-sizing:border-box;z-index:1}
ol.jsb li::before{content:"";position:absolute;top:7px;left:12px;right:0;height:2px;background:var(--bd)}ol.jsb li:last-child::before{display:none}
ol.jsb li.d i{background:#0f62fe;border-color:#0f62fe}ol.jsb li.d::before{background:#0f62fe}ol.jsb li.d{color:var(--tx2)}
ol.jsb li.c i{border-color:#0f62fe;box-shadow:0 0 0 4px rgba(15,98,254,.18);animation:jspulse 1.4s ease-in-out infinite}ol.jsb li.c{color:var(--tx);font-weight:600}
.jsbl{margin:8px 0 0;font-size:15px;color:var(--tx2)}
@media (prefers-reduced-motion:reduce){.jsm i.c,ol.jsb li.c i{animation:none}}
.prog span{font-size:13px;letter-spacing:.32px}
.ovb{width:48px;height:48px;border:0;background:none;color:var(--tx);display:grid;place-items:center;opacity:0;transition:opacity var(--fast) var(--std),background-color var(--fast) var(--std)}
tr:hover .ovb,tr.on .ovb,.ovb:focus-visible,.ovb[aria-expanded=true]{opacity:1}
.rowmenu>summary.ovb{display:grid;margin-left:auto}.rowmenu>summary.ovb .ic{width:16px;height:16px;fill:currentColor}.rowmenu[open]>summary.ovb,.rowmenu>summary.ovb.copied,tr.sel .ovb,tr[aria-selected=true] .ovb{opacity:1}
.ovb:hover{background:var(--bdi)}
.dt td.jidc{white-space:nowrap}
#datarows td.dact{width:1%;white-space:nowrap;vertical-align:middle;padding-top:4px;padding-bottom:4px}#datarows td.dact .runact{gap:0;align-items:center}
.ria{width:32px;height:32px;border:0;border-radius:var(--rs,4px);background:none;color:var(--muted);display:grid;place-items:center;cursor:pointer;opacity:0;transition:opacity var(--fast) var(--std)}
.ria .ic{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.4}.ria:hover{background:var(--bdi);color:var(--tx)}.rdel:hover,.ria[data-sure]{color:var(--bad)}.ria[data-sure]{width:auto;padding:0 8px;opacity:1;font-size:13px;white-space:nowrap}
tr:hover .ria,.ria:focus-visible{opacity:1}#datarows .rowmenu>summary.ovb{margin-left:0}
.rowmenu-list .btn.danger{color:var(--bad);background:transparent}.rowmenu-list .btn.danger:hover{background:var(--bdi)}.dt th.c-jid,.dt td.jidc{width:150px}.dt th.r .sa{margin-left:0;margin-right:8px}.jdel,.jdel0{display:inline-grid;place-items:center;width:24px;height:24px;margin:-4px -4px -4px 6px;vertical-align:middle}
.jdel{border:0;border-radius:4px;background:none;color:var(--muted);cursor:pointer;opacity:0;transition:opacity var(--fast) var(--std)}
.jdel .ic{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.4}
tr:hover .jdel,.jdel:focus-visible{opacity:1}.jdel:not(.jcp):hover{color:var(--bad);background:var(--bdi)}.jcp:hover{color:var(--tx);background:var(--bdi)}.jcp.copied{color:var(--ok)}.jcp+.jdel,.jcp+.jdel0{margin-left:2px}
.pg{display:flex;align-items:stretch;height:48px;border-top:1px solid var(--bd);font-size:15px;color:var(--tx2)}
.pg>*{display:flex;align-items:center;padding:0 16px;border-right:1px solid var(--bd)}
.pg .grow{flex:1}
.pg button{border:0;border-left:1px solid var(--bd);background:none;width:48px;justify-content:center;padding:0;color:var(--tx)}
.pg button:disabled{color:var(--bdi);cursor:default}
.advl{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.xempty{padding:48px 16px!important;color:var(--tx2);white-space:normal!important;cursor:default}
.xempty b{display:block;font:400 21px/29px var(--sans);color:var(--tx);margin-bottom:4px}
@container content (max-width:1000px){.c-kind{display:none}}

/* popover menus */
.pop{position:fixed;z-index:60;min-width:220px;background:var(--l1);box-shadow:0 2px 6px rgba(0,0,0,.3);padding:4px 0;max-height:72vh;overflow:auto;color:var(--tx);
  opacity:0;visibility:hidden;transform:translateY(-4px);transition:opacity var(--fast) var(--out),transform var(--fast) var(--out),visibility 0s var(--fast)}
.pop.on{opacity:1;visibility:visible;transform:none;transition:opacity var(--fast) var(--in),transform var(--fast) var(--in),visibility 0s}
.pop .pmh{padding:8px 16px 4px;font-size:13px;letter-spacing:.32px;color:var(--tx3)}
.pop button,.pop label,.pop a{display:flex;align-items:center;gap:12px;width:100%;min-height:40px;padding:0 16px;border:0;background:none;text-align:left;color:var(--tx);cursor:pointer;transition:background-color var(--fast) var(--std)}
.pop button:hover,.pop label:hover,.pop a:hover,.pop button:focus-visible{background:var(--hov);outline-offset:-2px}
.pop button small{margin-left:auto;color:var(--tx3);font-size:13px;font-family:var(--mono)}
.pop button.danger{color:var(--badc)}.pop button.danger:hover{background:#da1e28;color:#fff}
.pop hr{border:0;border-top:1px solid var(--bd);margin:4px 0}
.pop.pwide{min-width:340px}
.pop .d{display:block;font-size:13px;color:var(--tx3);letter-spacing:.32px;line-height:16px}
.pop button.two{padding:10px 16px;align-items:flex-start}
.pop button.two .ic{margin-top:2px}
.pop .who{padding:12px 16px;border-bottom:1px solid var(--bd);margin-bottom:4px}.pop .who b{display:block;font-weight:600}.pop .who span{font-size:13px;color:var(--tx2)}
/* account menu */
.pop:has(.acct){width:300px;min-width:300px;overflow-x:hidden}
.acct .ahead{display:flex;align-items:center;gap:12px;padding:12px 16px 12px}
.acct .aav{flex:none;display:grid;place-items:center;width:32px;height:32px;border-radius:50%;background:#0f62fe;color:#fff;font-weight:600;font-size:15px}
.acct .aid{min-width:0;display:flex;flex-direction:column;line-height:18px}.acct .aid b{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.acct .aid span{font-size:13px;color:var(--tx2)}
.acct .pmh{padding:8px 16px 4px}
.pop .acct button.arow{min-height:36px;padding:6px 16px;gap:12px;align-items:center}
.acct .arow .pic{flex:none;display:grid;place-items:center;color:var(--tx2)}
.acct .am{min-width:0;flex:1;display:flex;flex-direction:column;line-height:18px}
.acct .am b{font-weight:400;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.acct .ap{font:13px/17px var(--mono);color:var(--tx3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.acct .acp{flex:none;margin-left:auto;color:var(--tx3);opacity:0;transition:opacity var(--fast) var(--std)}.acct .arow:hover .acp,.acct .arow:focus-visible .acp{opacity:1}
.acct .acp.copied{opacity:1;color:var(--ok)}
.pop .acct .arow>.acp{flex:none;margin-left:auto;display:grid;place-items:center}
.pop .acct .psets{gap:0;padding:0}
.pop .acct .psets .tgl{min-height:36px;padding:6px 16px}
.pop .acct .psets .pslink{align-self:stretch;margin:0;padding:6px 16px;min-height:32px;text-align:left;color:var(--tx2);font-size:14px}
.pop .acct .psets .pslink:hover{background:var(--hov);color:var(--tx);text-decoration:none}

/* details panel of the Datasets and Models pages, built like the job panel */
#rpanel{position:absolute;top:0;right:0;bottom:0;width:var(--panw,520px);max-width:100%;background:var(--l1);display:flex;flex-direction:column;z-index:12;
  transform:translateX(100%);visibility:hidden;transition:transform var(--mod) var(--out),box-shadow var(--mod) var(--std),visibility 0s var(--mod)}
body.ropen #rpanel{transform:none;visibility:visible;box-shadow:-6px 0 16px rgba(0,0,0,.08),-3px 0 6px -4px rgba(0,0,0,.12),-9px 0 28px 8px rgba(0,0,0,.05);transition:transform var(--mod) var(--in),box-shadow var(--mod) var(--std),visibility 0s}
@media (min-width:1584px){body.ropen .content{padding-right:var(--panw,520px);transition:padding var(--mod) var(--in)}}
#rpanel .pbody{padding:16px 24px 24px}
#rpanel .dlcard{border:0;border-bottom:1px solid var(--bd);padding:0 0 16px;margin:0 0 16px;background:none}
#rpanel .dlcard>b{font:600 15px/19px var(--sans);display:block;margin-bottom:8px}
#rpanel .dlcard table{width:100%;border-collapse:collapse}#rpanel .dlcard td,#rpanel .dlcard th{padding:6px 8px 6px 0;vertical-align:top;font-size:14px}
#rpanel .pfoot{flex-wrap:wrap;gap:6px;padding:12px 16px}#rpanel .pfoot .xbtn{padding:0 10px}
#rpanel .dlcard td,#rpanel .dlcard code{overflow-wrap:anywhere;word-break:break-word}#rpanel .pbody{overflow-x:hidden}
#rpanel .dlcard td.muted:first-child{width:140px}
#rpanel .pnote{margin:12px 24px 0;padding:8px 12px;background:var(--l2);border-left:3px solid var(--bds);font-size:14px;line-height:18px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:160px;overflow:auto}
.mtab tbody tr[data-side],#datarows tr[data-side],#runs tr[data-side]{cursor:pointer}
.evup{color:var(--okc)}.evdown{color:var(--badc)}
.mtab tbody tr.on td,#datarows tr.on td,#runs tr.on td{background:var(--sel)}
/* details panel */
#panel{position:absolute;top:0;right:0;bottom:0;width:var(--panw,520px);max-width:100%;background:var(--l1);border-left:1px solid var(--bd);display:flex;flex-direction:column;z-index:12;
  transform:translateX(100%);visibility:hidden;transition:transform var(--mod) var(--out),box-shadow var(--mod) var(--std),visibility 0s var(--mod)}
body.open #panel{transform:none;visibility:visible;box-shadow:-2px 0 6px rgba(0,0,0,.18);transition:transform var(--mod) var(--in),box-shadow var(--mod) var(--std),visibility 0s}
@media (min-width:1584px){body.open .content{padding-right:var(--panw,520px);transition:padding var(--mod) var(--in)}.content{transition:padding var(--mod) var(--out)}body.open #panel{box-shadow:none}}
.phd{padding:16px 8px 0 24px;display:flex;gap:8px}
.phd .w{flex:1;min-width:0;padding-top:8px}
.phd small{font-size:13px;letter-spacing:.32px;color:var(--tx2);display:flex;gap:8px;align-items:center}
.phd h2{margin:4px 0 8px;font:400 21px/29px var(--sans);overflow-wrap:anywhere;display:block}
.reason{margin:12px 24px 0;padding:8px 12px;background:var(--badbg);border-left:3px solid var(--badc);font-size:14px;line-height:18px;overflow-wrap:anywhere}
.reason.neutral{background:var(--l2);border-color:var(--bds)}
.reason ul{margin:4px 0 0;padding-left:16px}
.ptabs{margin-top:16px;padding:0 8px;box-shadow:inset 0 -1px 0 var(--bd);overflow-x:auto;scrollbar-width:none}
.ptabs button{height:40px;padding:0 12px}
.pbody{flex:1;overflow:auto;padding:0 0 24px}
.pbody>*{animation:cfade var(--mod) var(--in) both}
.blk{padding:24px 24px 0}
.blk h3{margin:0 0 12px;font:600 15px/19px var(--sans);display:flex;justify-content:space-between;align-items:baseline;color:var(--tx);letter-spacing:.16px}
.blk h3 small{font-weight:400;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.big{display:flex;align-items:baseline;gap:8px}
.big b{font:300 29px/37px var(--sans)}.big span{color:var(--tx2);font-size:13px;letter-spacing:.32px}
.pbar{height:8px;background:var(--l3);margin:8px 0 6px;overflow:hidden}
.pbar.bad i{background:var(--badc)}.pbar.done i{background:var(--tx3)}
.pmeta{display:flex;justify-content:space-between;gap:12px;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
#panel dl{display:grid;grid-template-columns:136px 1fr;margin:0}
#panel dt,#panel dd{padding:10px 0;border-bottom:1px solid var(--bd);margin:0}
#panel dt{color:var(--tx2);font-size:13px;letter-spacing:.32px;line-height:20px}
#panel dd{overflow-wrap:anywhere;color:var(--tx)}
#panel dd a{color:var(--link)}
.mgrid{display:grid;grid-template-columns:1fr;gap:1px;background:var(--bd);border:1px solid var(--bd)}
.mgrid.three{grid-template-columns:repeat(3,1fr)}
.mcard{background:var(--l1);padding:12px 16px;display:flex;flex-direction:column;justify-content:space-between;gap:4px}   /* values line up even when a label wraps */
.mcard .k{font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.mcard .v{font:300 25px/33px var(--sans)}
.mcard .v small{font-size:13px;color:var(--tx2)}
.heat{display:grid;grid-template-columns:72px repeat(var(--g,8),1fr) 44px;gap:2px;align-items:center;font-size:13px}
.heat .c{height:24px;animation:cfadeonly var(--slow) var(--std) both}
.heat .n{font-family:var(--mono);color:var(--tx2);overflow:hidden;text-overflow:ellipsis}
.heat .a{font-family:var(--mono);text-align:right}
.ramp{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--tx2);margin-top:12px}
.ramp .r{display:flex;height:8px;width:160px}.ramp .r i{flex:1}
.xhint{font-size:13px;letter-spacing:.32px;color:var(--tx2);margin:12px 0 0}
.xtl{list-style:none;margin:0;padding:0}
.xtl li{position:relative;padding:0 0 16px 24px;font-size:14px}
.xtl li::before{content:"";position:absolute;left:4px;top:5px;width:8px;height:8px;background:var(--l1);box-shadow:0 0 0 2px var(--bds)}
.xtl li.done::before{background:var(--tx2);box-shadow:0 0 0 2px var(--tx2)}
.xtl li.now::before{background:var(--ac);box-shadow:0 0 0 2px var(--ac)}
.xtl li::after{content:"";position:absolute;left:8px;top:15px;bottom:-1px;width:1px;background:var(--bdi)}
.xtl li:last-child::after{display:none}
.xtl time{display:block;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.logbar{display:flex;gap:1px;align-items:stretch;margin:24px 24px 0;height:32px}
.logbar select{background:var(--l2);color:var(--tx);border:0;border-bottom:1px solid var(--bds);padding:0 12px;font:inherit}
.logbar label{display:flex;align-items:center;gap:8px;padding:0 12px;font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.logbar .grow{flex:1}
.plog{margin:8px 24px 0;background:#161616;color:#c6c6c6;font:13px/21px var(--mono);padding:8px 0;overflow:auto;max-height:520px}
.plog div{padding:0 16px;white-space:pre-wrap;word-break:break-word}
.plog div:hover{background:#262626}
.plog .W{color:#f1c21b}.plog .E{color:#ff8389}
.pfoot{display:flex;gap:1px;border-top:1px solid var(--bd)}
.pfoot .xbtn{flex:1;min-width:0;height:64px;align-items:flex-start;padding-top:14px}
.pfoot .xbtn.solo{flex:1}

@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:1ms!important;animation-delay:0s!important;transition-duration:1ms!important}}
@media (max-width:1055px){
  #navbtn{display:grid}.prod{width:auto;border-right:0}
  #sidenav{position:fixed;left:0;top:48px;bottom:0;transform:translateX(-100%);visibility:hidden;transition:transform var(--mod) var(--out),visibility 0s var(--mod);box-shadow:2px 0 6px rgba(0,0,0,.2)}
  body.nav #sidenav{transform:none;visibility:visible;transition:transform var(--mod) var(--in),visibility 0s}
  body.nav .scrim{opacity:1;visibility:visible;transition:opacity var(--mod) var(--std),visibility 0s}
  body{grid-template-columns:0 minmax(0,1fr)}
  .overview{grid-template-columns:repeat(2,minmax(0,1fr))}.cnodes{grid-column:1/-1}
}

/* menus built from the page's offers, inside the popover */
.pop .xmi{min-height:48px}
.pop .pic{display:grid;place-items:center;width:16px;height:16px;flex:none;margin-top:2px}
.pop .pic svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
.pop .xmi>span:not(.pic):not(.tag):not(.acp){flex:1;min-width:0}
.pop .xmi .tag{margin-left:auto;flex:none}
.pop .xmi.off,.pop .xmi.off:hover{cursor:default;color:var(--tx3);background:none}
/* the other pages, inside the shell */
.view .phead{margin:0 0 32px;padding:0;background:none;border:0}
.view .phead::before{color:var(--tx2);font-size:13px;letter-spacing:.32px}
.view .phead h1{font:300 33px/41px var(--sans);margin:8px 0 0}
#foot{margin:48px 0 0;padding-top:16px;border-top:1px solid var(--bd);color:var(--tx3);font-size:13px;letter-spacing:.32px}
#foot a{color:var(--link)}
#jobs .warnbar{margin:0 0 24px}
.nfoot #updated{width:auto}
.toast{top:64px;z-index:70}
header.shell .gpupop{margin-top:0;right:0;top:48px}
body:has(.byepage){display:block;overflow:auto}
.sumrow:has(.stat){display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1px;background:var(--bd);border:0;margin:0 0 32px}
.card.stat{background:var(--l1);border:0;padding:16px;margin:0;display:flex;flex-direction:column;min-height:112px}
.card.stat .k{font-size:13px;letter-spacing:.32px;color:var(--tx2)}
.card.stat .v{font:300 33px/41px var(--sans);color:var(--tx);margin:8px 0 auto}
.card.stat .s{font-size:13px;letter-spacing:.32px;color:var(--tx2)}
th.num{font-family:var(--sans);font-size:13px}.dt th.num{font-size:15px}
.c-name{max-width:340px}
/* ===== Theme: Ant Design (system font, 14px text, white cards on a light gray page, rounded corners, #1677ff) ===== */
:root{
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"Noto Sans",sans-serif;
  --serif:var(--sans);
  --mono:"SFMono-Regular",Consolas,"Liberation Mono",Menlo,Courier,monospace;
  --bg:#f5f5f5;--surface:#fff;--surface-2:#fafafa;--border:#f0f0f0;--border-strong:#d9d9d9;--text:#1f1f1f;--muted:#595959;
  --radius:8px;--radius-sm:6px;--shadow-1:0 1px 2px rgba(0,0,0,.03),0 1px 6px -1px rgba(0,0,0,.02),0 2px 4px rgba(0,0,0,.02);
  --shadow-2:0 6px 16px rgba(0,0,0,.08),0 3px 6px -4px rgba(0,0,0,.12),0 9px 28px 8px rgba(0,0,0,.05);
  --ring:0 0 0 2px rgba(5,145,255,.2);--ink:#1f1f1f;--paper:#f5f5f5;
  --accent:#1677ff;--accent-ink:#0958d9;--accent-soft:#e6f4ff;
  --ok:#389e0d;--ok-soft:#f6ffed;--warn:#d48806;--warn-soft:#fffbe6;--bad:#ff4d4f;--bad-soft:#fff2f0;--info:#1677ff;--info-soft:#e6f4ff;
  --l1:#fff;--l2:#fafafa;--l3:#f0f0f0;--hov:#f5f5f5;--sel:#e6f4ff;--bd:#f0f0f0;--bds:#bfbfbf;--bdi:#d9d9d9;
  --tx:#1f1f1f;--tx2:#4d4d4d;--tx3:#666666;--ac:#1677ff;--acs:#e6f4ff;--link:#1677ff;
  --okc:#52c41a;--badc:#ff4d4f;--badbg:#fff2f0;--th:#fafafa;--overlay:rgba(0,0,0,.45);
  --c1:#1677ff;--c2:#eb2f96;
  --h0:#f0f5ff;--h1:#d6e4ff;--h2:#adc6ff;--h3:#85a5ff;--h4:#597ef7;--h5:#2f54eb;--h6:#1d39c4;--h7:#10239e;
  --sider:#001529;--sider-tx:rgba(255,255,255,.65);--sider-hov:rgba(255,255,255,.08);--sider-sub:#000c17;
  --hdr:#fff;--hdr-tx:#1f1f1f;--hdr-bd:#f0f0f0;--hdr-hov:rgba(0,0,0,.04);
  --r:8px;--rs:6px;--sh:0 1px 2px rgba(0,0,0,.03),0 1px 6px -1px rgba(0,0,0,.02),0 2px 4px rgba(0,0,0,.02);
}
:root[data-theme=dark]{
  --bg:#000;--surface:#141414;--surface-2:#1f1f1f;--border:#303030;--border-strong:#424242;--text:rgba(255,255,255,.85);--muted:rgba(255,255,255,.65);
  --ink:rgba(255,255,255,.85);--paper:#000;--accent:#1668dc;--accent-ink:#3c89e8;--accent-soft:#111a2c;
  --ok:#49aa19;--ok-soft:#162312;--warn:#d89614;--warn-soft:#2b2111;--bad:#dc4446;--bad-soft:#2c1618;--info:#1668dc;--info-soft:#111a2c;
  --l1:#141414;--l2:#1f1f1f;--l3:#303030;--hov:rgba(255,255,255,.06);--sel:#111a2c;--bd:#303030;--bds:#595959;--bdi:#424242;
  --tx:rgba(255,255,255,.85);--tx2:rgba(255,255,255,.75);--tx3:rgba(255,255,255,.62);--ac:#1668dc;--acs:#111a2c;--link:#3c89e8;
  --okc:#49aa19;--badc:#dc4446;--badbg:#2c1618;--th:#1d1d1d;--overlay:rgba(0,0,0,.65);
  --h0:#131629;--h1:#161d40;--h2:#1c2755;--h3:#203175;--h4:#263ea0;--h5:#2b4acb;--h6:#5373e0;--h7:#7f9ef3;
  --sider:#141414;--sider-sub:#0a0a0a;--hdr:#141414;--hdr-tx:rgba(255,255,255,.85);--hdr-bd:#303030;--hdr-hov:rgba(255,255,255,.08);
  --sh:none;
}
body{font:15px/1.5714 var(--sans);letter-spacing:0;background:var(--bg);color:var(--tx)}
:focus-visible{outline:2px solid #91caff;outline-offset:1px}

/* header: light bar with a thin line, like the Ant Design Pro layout */
header.shell{background:var(--hdr);color:var(--hdr-tx);border-bottom:1px solid var(--hdr-bd);box-shadow:0 1px 4px rgba(0,21,41,.08)}
.hbtn{color:var(--hdr-tx)}.hbtn:hover{background:var(--hdr-hov);color:var(--hdr-tx)}
.prod{color:var(--hdr-tx);border-right:0;font-size:17px;font-weight:600}
.prod b{font-weight:600}
.search{color:var(--tx3)}.search:focus-within{background:none}
.search input{color:var(--tx)}.search input::placeholder{color:var(--tx3)}
.search{margin:8px 0;padding:0 11px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);transition:border-color .2s}
.search{flex:0 1 360px;height:32px;margin:0;align-self:center;gap:8px;padding:0 8px 0 10px;font-size:14px}.search input{font-size:14px}.search .ic{width:14px;height:14px}
.search:hover,.search:focus-within{border-color:#4096ff}
.search kbd{border-color:var(--bdi);color:var(--tx3);border-radius:4px;background:var(--l2)}
.cstat{color:var(--tx2);border-left:0;font-size:15px}.cstat:hover{background:var(--hdr-hov);color:var(--tx)}
#gpubtn{height:32px;align-self:center;gap:10px;padding:0 12px;margin-right:8px;border:1px solid var(--bdi);border-radius:var(--rs);font-size:14px;letter-spacing:0;color:var(--tx2);font-variant-numeric:tabular-nums}
#gpubtn:hover,#gpubtn[aria-expanded=true]{border-color:#4096ff;background:var(--l1);color:var(--tx)}
#gpubtn b{font-weight:600;color:var(--tx)}#gpubtn .gof{color:var(--tx3)}
.gmeter{position:relative;width:36px;height:6px;border-radius:3px;background:var(--bd,#e0e0e0);overflow:hidden;flex:none}
.gmeter i{position:absolute;left:0;top:0;bottom:0;width:0;background:var(--ok,#24a148);border-radius:3px;transition:width var(--mod,.3s) var(--std,ease)}

.badge-n{box-shadow:0 0 0 1px var(--hdr)}
.avatar{border-radius:50%;background:#1677ff;color:#fff;width:28px;height:28px;font-size:14px}

/* side menu: dark, like Ant Design's dark Menu */
#sidenav{background:var(--sider);border-right:0;color:var(--sider-tx)}
.ngh{color:var(--sider-tx);font-weight:400;height:40px;margin:4px 4px;width:calc(100% - 8px);border-radius:var(--rs);transition:color .2s,background .2s}
.ngh:hover{background:none;color:#fff}
.items>div{background:var(--sider-sub);margin:0}
.ni{color:var(--sider-tx);height:40px;border-left:0;margin:4px 4px;width:calc(100% - 8px);border-radius:var(--rs);padding-left:44px;transition:color .2s,background .2s}
.ni:hover{background:none;color:#fff}
.ni.on{background:#1677ff;color:#fff;font-weight:400}
.ni.topi{padding-left:24px;color:var(--sider-tx)}.ni.topi.on{color:#fff}
.ni .tag,.ngh .tag{background:rgba(255,255,255,.12);color:rgba(255,255,255,.75);border:0}
.nsep{background:rgba(255,255,255,.1)}
.nfoot{border-top:1px solid rgba(255,255,255,.1);color:rgba(255,255,255,.7);font-size:13px}
.nfoot a{color:#4096ff}

/* page header and text sizes */
.inner{padding:24px}
.crumb{font-size:15px;letter-spacing:0;color:var(--tx3)}.crumb a{color:var(--tx3)}.crumb a:hover{color:var(--tx)}
.ph{margin:8px 0 24px;align-items:center}
.ph h1,.phead h1,.view .phead h1{font:600 21px/29px var(--sans);color:var(--tx)}
.ph .meta,.phead p{font-size:15px;letter-spacing:0;color:var(--tx2);margin-top:4px}
.ph .meta b{font-weight:400}
.view .phead{margin:0 0 24px}
.view .phead::before{font-size:15px;letter-spacing:0;color:var(--tx3)}

/* buttons */
.xbtn{height:32px;min-width:0;gap:8px;padding:0 15px;border-radius:var(--rs);justify-content:center;background:#1677ff;box-shadow:0 2px 0 rgba(5,145,255,.1);transition:background .2s}
.xbtn:hover{background:#4096ff}.xbtn:active{background:#0958d9}
.xbtn.md{height:40px;padding:0 15px;font-size:17px}
.xbtn.x2{background:var(--l1);color:var(--tx);box-shadow:0 0 0 1px var(--bdi) inset}.xbtn.x2:hover{background:var(--l1);color:#4096ff;box-shadow:0 0 0 1px #4096ff inset}
.xbtn.ghost{background:none;box-shadow:none;color:var(--link)}.xbtn.ghost:hover{background:var(--hov)}
.xbtn.danger{background:#ff4d4f}.xbtn.danger:hover{background:#ff7875}.xbtn.danger.confirm{background:#cf1322}
.xbtn:disabled,.xbtn[aria-disabled=true]{background:var(--l2);color:var(--tx3);box-shadow:0 0 0 1px var(--bdi) inset}
.ibtn{border-radius:var(--rs)}
.btn{border-radius:var(--rs);border-color:var(--bdi);font-weight:400;letter-spacing:0}
.btn:hover{color:#4096ff;border-color:#4096ff}
.btn.primary,.btn.solid{background:#1677ff;border-color:#1677ff;color:#fff}.btn.primary:hover,.btn.solid:hover{background:#4096ff;border-color:#4096ff;color:#fff}

/* alert */
.xnote .box{border-left:0;border-radius:var(--r);border:1px solid #ffccc7;background:#fff2f0;box-shadow:none;padding:12px 8px 12px 16px;align-items:center}
:root[data-theme=dark] .xnote .box{border-color:#58181c;background:#2c1618}
.xnote .ic{color:#ff4d4f;width:18px;height:18px}
.xnote .xbtn.ghost,.xnote .ibtn{margin-top:0}

/* statistic cards */
.overview{gap:16px;background:none;border:0;margin-bottom:24px}
@media (min-width:1400px){.overview{grid-template-columns:repeat(4,minmax(110px,1fr)) minmax(320px,2.2fr)}}
.kpi,.cnodes{border-radius:var(--r);box-shadow:var(--sh);padding:20px 24px;min-height:0}
.kpi>span{white-space:normal;line-height:20px}.kpi>b{white-space:normal;overflow-wrap:anywhere}.kpi>b small{white-space:nowrap}
.ddb{white-space:nowrap;flex:none}
.kpi span,.cnodes .hd,.cnodes .hd b{font-size:15px;letter-spacing:0;color:var(--tx3)}
.kpi b{font:400 31px/39px var(--sans);color:var(--tx);margin-top:4px}
.kpi b small{font-size:15px;color:var(--tx2)}
.kpi .sub{font-size:15px;letter-spacing:0;color:var(--tx2);margin-top:16px;padding-top:12px;border-top:1px solid var(--bd)}
.meter,.pbar{border-radius:100px;background:var(--l3)}.meter i,.pbar i{border-radius:100px}
.nd{border-radius:2px}
.lg{font-size:13px;letter-spacing:0;gap:4px 10px}.lg span{gap:4px}
.lg b{font-family:var(--sans)}

/* table card */
.dt{border-radius:var(--r);box-shadow:var(--sh);overflow:hidden}
.dth{padding:16px 24px;border-bottom:1px solid var(--bd)}
.dth h2{font:600 17px/25px var(--sans)}
.dth span{font-size:15px;letter-spacing:0;color:var(--tx3)}
.tb{height:56px;padding:12px 24px;gap:16px;overflow:visible}
.sbox{flex:0 1 360px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);padding:0 11px;height:32px}
.sbox,.sbox *{cursor:text}.sbox:hover,.sbox:focus-within{border-color:#4096ff;outline:0;box-shadow:0 0 0 2px rgba(5,145,255,.1)}
.ftb .sbox,.view[data-view=home] .tb .sbox{flex:0 1 240px;transition:flex-basis .24s cubic-bezier(.2,0,.38,.9),border-color .1s,box-shadow .1s}
.ftb .sbox:focus-within,.ftb .sbox:has(input:not(:placeholder-shown)),.view[data-view=home] .tb .sbox:focus-within,.view[data-view=home] .tb .sbox:has(input:not(:placeholder-shown)){flex-basis:520px}   /* search widens while you type in it, and stays wide while it holds a filter */
@media (prefers-reduced-motion:reduce){.ftb .sbox{transition:none}}
.tabs{margin-left:auto}
.tabs button{box-shadow:none;padding:0 12px;color:var(--tx2);border-radius:var(--rs)}
.tabs button:hover{background:var(--hov);color:var(--tx)}
.tabs button.on{color:#1677ff;font-weight:400;background:var(--acs)}
.tabs button .n{font-family:var(--sans);color:inherit;opacity:.75}
.tabs .cink{display:block;top:0;bottom:0;height:auto;border-radius:var(--rs);background:var(--acs);z-index:0;transition:transform .22s cubic-bezier(.2,0,.38,.9),width .22s cubic-bezier(.2,0,.38,.9)}
.tabs button{position:relative;z-index:1}.tabs.glide button.on{background:transparent}
@media (prefers-reduced-motion:reduce){.tabs .cink{transition:none}}
.ddb{border:1px solid var(--bdi);border-radius:var(--rs);height:32px;padding:0 11px}
.ddb:hover{background:none;border-color:#4096ff;color:#4096ff}
.batch{border-radius:0;background:#e6f4ff;color:var(--tx)}
:root[data-theme=dark] .batch{background:#111a2c}
.batch button{color:#1677ff;height:56px}.batch button:hover{background:rgba(22,119,255,.08)}
.batch .sep{background:var(--bdi)}
.dt th{background:var(--th);font-weight:600;height:54px;border-bottom:1px solid var(--bd);font-size:15px;letter-spacing:0}
.dt th.sortable:hover{background:var(--l3)}
:root[data-theme=dark] .dt th.sortable:hover{background:#262626}
.dt td{height:56px;border-top:0;border-bottom:1px solid var(--bd);color:var(--tx)}
.dt tbody tr:hover td{background:var(--l2)}
.dt tbody tr.on td{background:var(--sel)}
.dt tbody tr.on td:first-child{box-shadow:none}
.dt td .sb,.sb{font-size:13px;letter-spacing:0;color:var(--tx3);line-height:20px}
.dt input[type=checkbox]{border:1px solid var(--bdi);border-radius:4px;background:var(--l1)}
.dt input[type=checkbox]:checked,.dt input[type=checkbox]:indeterminate{background:#1677ff;border-color:#1677ff}
.dt input[type=checkbox]:checked::after{border-color:#fff}.dt input[type=checkbox]:indeterminate::after{background:#fff}
.prog span{font-size:15px;letter-spacing:0;color:var(--tx2)}
.ovb{border-radius:var(--rs);width:32px;height:32px}
.pg{height:64px;padding:0 24px;border-top:0;gap:8px;align-items:center;font-size:15px}
.pg>*{border:0;padding:0 8px}
.pg button{border:1px solid var(--bdi);border-radius:var(--rs);width:32px;height:32px}
.pg button:hover:not(:disabled){border-color:#4096ff;color:#4096ff}
.c-id,td.r{font-family:var(--sans)}

/* popovers, panel, dialogs */
.pop{border-radius:var(--r);box-shadow:var(--shadow-2);padding:4px}
.pop button,.pop label,.pop a{border-radius:4px;min-height:36px;padding:0 12px}
.pop .pmh{font-size:13px;letter-spacing:0;padding:8px 12px 4px}
.pop .d,.pop .who span{font-size:13px;letter-spacing:0}
.pop button.danger:hover{background:#fff2f0;color:#ff4d4f}
:root[data-theme=dark] .pop{background:#1f1f1f}
#panel{border-left:0}
body.open #panel{box-shadow:-6px 0 16px rgba(0,0,0,.08),-3px 0 6px -4px rgba(0,0,0,.12),-9px 0 28px 8px rgba(0,0,0,.05)}
.phd small,.blk h3 small,.big span,.pmeta,#panel dt,.mcard .k,.xhint,.xtl time,.logbar label{font-size:15px;letter-spacing:0}
.phd small,.big span,.pmeta,#panel dt,.mcard .k{color:var(--tx3)}
.phd h2{font:600 17px/25px var(--sans)}
.reason{border-left:0;border:1px solid #ffccc7;border-radius:var(--r);font-size:15px;line-height:22px;padding:8px 12px}
.reason.neutral{border-color:var(--bdi);background:var(--l2)}
:root[data-theme=dark] .reason{border-color:#58181c}
.ptabs{box-shadow:inset 0 -1px 0 var(--bd)}
.ptabs button.on{color:#1677ff;font-weight:400;box-shadow:inset 0 -2px 0 #1677ff}
.ptabs .cink{display:none}
.big b,.mcard .v{font-weight:400}
.mgrid{gap:0;border-radius:var(--r);overflow:hidden;border-color:var(--bd)}
.mcard{box-shadow:inset -1px -1px 0 var(--bd)}
.logbar select{border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1)}
.plog{border-radius:var(--r);background:#141414}
.pfoot{gap:8px;padding:12px 16px;border-top:1px solid var(--bd)}
.pfoot{flex-wrap:wrap}.pfoot .xbtn{height:32px;padding:0 12px;align-items:center;flex:0 0 auto;justify-content:center;white-space:nowrap}.pfoot .xbtn.xic{padding:0 8px}.pfoot .xbtn.danger.xic{margin-left:auto}
.pfoot .xbtn.x2,.pfoot .xbtn:not(.danger):not(:first-child){background:var(--l1);color:var(--tx);box-shadow:0 0 0 1px var(--bdi) inset}
.pfoot .xbtn.danger{background:var(--l1);color:#ff4d4f;box-shadow:0 0 0 1px #ff4d4f inset}
.pfoot .xbtn.danger:hover{background:#fff2f0}
.pfoot .xbtn.danger.confirm{background:#ff4d4f;color:#fff}
.pfoot .xbtn[data-restart].confirm{background:#1677ff;color:#fff;box-shadow:none}
dialog,.dlg,.modal{border-radius:var(--r)}
.tag{border-radius:4px;height:22px;padding:0 7px;border:1px solid var(--bdi);background:var(--l2);font-size:13px;letter-spacing:0}

/* the other pages */
.mi.acard,.sumtile,.card,.card.stat{border-radius:var(--r)}
.mi.acard,.sumtile{box-shadow:var(--sh)!important;border:0}
.agrid{gap:16px!important}
.sumrow:has(.stat){gap:16px;background:none}
.card.stat{box-shadow:var(--sh)}
.card.stat .k,.card.stat .s{font-size:15px;letter-spacing:0;color:var(--tx3)}
.card.stat .v{font-weight:400;font-size:31px}
input:not([type=checkbox]):not([type=radio]),select,textarea{border-radius:var(--rs)}
#foot{font-size:13px;letter-spacing:0}
.ni.topi{height:40px}
#sidenav{padding-top:4px}
#sidenav{position:relative}#sidenav .ni{position:relative;z-index:1}#sidenav.glide .ni:hover:not(.on){background:transparent}
#sidenav .nglide{position:absolute;left:0;right:0;top:0;height:0;background:var(--hov);opacity:0;pointer-events:none;z-index:0;transition:transform .2s cubic-bezier(.2,0,.38,.9),height .2s cubic-bezier(.2,0,.38,.9),opacity .15s}
#sidenav.glide .nglide{opacity:1}
@media (prefers-reduced-motion:reduce){#sidenav .nglide{transition:opacity .15s}}
.kpi .sub{margin-top:auto}
.cnodes .hd b{font-size:13px}#npart{font:inherit;color:var(--tx2);background:transparent;border:0;border-bottom:1px solid var(--bd);padding:0 2px;cursor:pointer}
#sidenav>*{flex-shrink:0}
body *{letter-spacing:0!important}
.chipb{border-color:var(--bdi);border-radius:var(--rs);font-size:15px;padding:4px 15px}
.chipb:hover{border-color:#4096ff;color:#4096ff}
.chipb[aria-pressed=true]{background:#1677ff;border-color:#1677ff;color:#fff}
label.lbl{font-size:15px;font-weight:400;color:var(--tx);margin-bottom:8px}
th.num{font-weight:600}
.mi.acard .d,.mi.acard small,.mi.acard p{font-size:15px}
.hstats{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(180px,1fr))!important;gap:16px!important;background:none!important;border:0!important;margin:0 0 24px!important}
.hstats .sumtile{display:flex;flex-direction:column;align-items:stretch;text-align:left;background:var(--l1);border:0;border-radius:var(--r);padding:20px 24px 16px;min-height:0;color:var(--tx);cursor:pointer;font:inherit;transition:box-shadow .2s}
.hstats .sumtile:hover{background:var(--l1);box-shadow:0 1px 2px -2px rgba(0,0,0,.16),0 3px 6px rgba(0,0,0,.12),0 5px 12px 4px rgba(0,0,0,.09)!important}
.hstats div.sumtile{cursor:default}.hstats div.sumtile:hover{box-shadow:var(--sh)!important}
.hstats .k{font-size:15px;color:var(--tx3)}
.hstats .v{display:block;font:400 31px/39px var(--sans);color:var(--tx);margin-top:4px}
.hstats .v small{font-size:15px;color:var(--tx2);font-weight:400}
.hstats .v.ring{display:flex;align-items:center;gap:12px;font-size:15px;line-height:20px}
.hstats .s{display:block;margin-top:auto;padding-top:12px;border-top:1px solid var(--bd);font-size:15px;color:var(--tx2)}
.hstats .v+.s{margin-top:16px}
.hgrid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(320px,1fr);gap:16px;align-items:start}
.hcard{background:var(--l1);border-radius:var(--r);box-shadow:var(--sh);overflow:hidden}
.hch{display:flex;align-items:center;justify-content:space-between;padding:16px 24px;border-bottom:1px solid var(--bd)}
.hch h2{margin:0;font:600 17px/25px var(--sans);color:var(--tx)}
.hcard .mi.hlink{width:auto;padding:0;background:none;color:var(--link);font-size:15px}
.hcard .mi.hlink:hover{background:none;color:#4096ff}
.hcard .hlinks{display:flex;gap:20px}
#rpanel .pedit .srow{margin-bottom:16px}#rpanel .pedit input[type=text],#rpanel .pedit textarea{width:100%;box-sizing:border-box}
.logfull{display:flex;align-items:center;gap:16px;margin:8px 24px 0;font-size:14px}.logfull a{display:inline-flex;align-items:center;gap:4px;color:var(--link);text-decoration:none}.logfull a:hover{text-decoration:underline}.logfull .ic{width:14px;height:14px}
/* Home charts: one series each in the accent colour, thin marks, quiet grid, a tooltip on hover */
:root{--viz:#1677ff}:root[data-theme=dark]{--viz:#3c89e8}
.hgrid.h2c{grid-template-columns:minmax(0,1fr) minmax(0,1fr);margin-top:24px}
@media (max-width:1100px){.hgrid.h2c{grid-template-columns:1fr}}
.vcard{position:relative}
.vcard .hch h2{margin:0}
.vsub{display:block;font-size:13px;color:var(--tx3);margin-top:2px}
.vnum{font:400 21px/29px var(--sans);font-variant-numeric:tabular-nums;white-space:nowrap}
.vnum small{font-size:13px;color:var(--tx3);margin-left:4px}
.vbody{padding:8px 24px 16px;min-height:200px}
.vbody svg{display:block;width:100%;overflow:visible}
.vbody .grid{stroke:var(--bd);stroke-width:1}
.vbody .axis{fill:var(--tx3);font:12px var(--sans)}
.vbody .bar{fill:var(--viz)}
.vbody .hit{fill:transparent;cursor:default}
.vbody .hit:hover+.bar,.vbody g.on .bar{opacity:.75}
.vbody .best{fill:none;stroke:var(--tx3);stroke-width:2}
.vbody .dot{fill:var(--viz);stroke:var(--l1);stroke-width:2}
.vbody g.on .dot{r:6}
.vbody .lbl{fill:var(--tx2);font:13px var(--sans)}
.vbody .empty{display:grid;place-items:center;height:180px;color:var(--tx3);font-size:14px}
.vtip{position:absolute;z-index:5;pointer-events:none;background:var(--l1);border:1px solid var(--bd);border-radius:var(--rs);box-shadow:0 6px 16px rgba(0,0,0,.08);padding:8px 12px;font-size:13px;line-height:18px;white-space:nowrap;color:var(--tx)}
.vtip b{font-weight:600}.vtip span{color:var(--tx2)}

/* Start inference: who can use it, GPUs */
.svwho .svname,.svgpu{display:flex;align-items:center;gap:12px}.svwho .svname{margin-top:12px}.svwho .svname input{flex:1;min-width:0}.svname label,.svgpu label{font-size:14px;flex:none}.svgpu label{margin-left:12px}.svgpu select{width:120px}.svwho #f-servers{flex:none;width:88px}
/* API access */
.ackpi{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:24px}
.acbar{display:flex;align-items:center;gap:16px;padding:16px 24px;margin-bottom:16px;background:var(--l1);border:1px solid var(--bd);border-left:4px solid var(--ok);border-radius:var(--rs)}.acbar[hidden]{display:none}
.acbar.off{border-left-color:var(--warn);background:var(--warn-soft)}
.acbi{display:flex;flex:none}.acbi svg{width:24px;height:24px}
.acbt{flex:1;min-width:0}.acbt b{display:block;font-size:16px;line-height:24px;font-weight:600}.acbt span{display:block;font-size:14px;line-height:20px;color:var(--tx2);overflow-wrap:anywhere}
.acbar>button{flex:none}
.view[data-view=access]>.dt,.view[data-view=access]>.hgrid{margin-bottom:24px}
#aptab tbody tr:not(.nohit),#astab tbody tr[data-acjob]{cursor:pointer}
#aptab td,#astab td:not(.jidc),#acchg td{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#astab td.jidc{overflow:visible}
#aptab .sb,#astab .sb{overflow:hidden;text-overflow:ellipsis}
dialog#acbox{height:fit-content!important;min-height:0}#acbox .dlgbody{flex:0 1 auto}#acbox .dlg-foot:has(#acgo[hidden]){display:none}
#acbox .srow{margin-bottom:16px}#acbox .acnum .srow{margin-bottom:0}#acbox .acnum{margin-bottom:16px}
.acconn{padding:16px 24px 20px;min-height:216px}.acconn dl{margin:0;display:grid;grid-template-columns:96px minmax(0,1fr);gap:10px 12px;font-size:14px}.acconn dt{color:var(--tx3)}.acconn dd{margin:0;overflow-wrap:anywhere}
.acconn pre,#acbox pre{margin:0;padding:12px;background:var(--l2);border-radius:var(--rs);font:13px/1.55 var(--mono);overflow-x:auto;white-space:pre}
.acconn .accopy{margin-top:12px}.acconn p{margin:12px 0 0;font-size:14px;color:var(--tx2)}
.ackey{display:flex;gap:8px;align-items:center}.ackey input{flex:1;min-width:0;font:14px var(--mono)!important}
.ackeyrow{padding:12px 0;border-bottom:1px solid var(--bd)}.ackeyrow:last-child{border-bottom:0}
.ackeyrow .h{display:flex;align-items:center;gap:8px}.ackeyrow .h b{font-weight:600;font-size:14px}.ackeyrow .h code{font:13px var(--mono);color:var(--tx2)}.ackeyrow .h .g{margin-left:auto;display:flex;gap:6px}
.ackeyrow .d{font-size:13px;color:var(--tx3);margin-top:4px}
.acwarn{margin:0 0 24px;padding:10px 16px;border-left:3px solid var(--warn);background:var(--l1);font-size:14px;box-shadow:var(--sh)}
.acnum{display:grid;grid-template-columns:1fr 1fr;gap:16px 22px}.acnum input{width:100%!important;box-sizing:border-box}

/* Home: three columns, the first an "At a glance" list (not the tile strip of the Jobs page) */
.hgrid.h3{grid-template-columns:minmax(280px,.85fr) minmax(0,1fr) minmax(0,1fr)}
@media (max-width:1400px){.hgrid.h3{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.hgrid.h3>:first-child{grid-column:1/-1}.hgrid.h3 .glance{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}}
.glance{display:flex;flex-direction:column}
.pg.pgs{white-space:nowrap}.pg.pgs .grow{color:var(--tx3);font-size:14px}
.gl{position:relative;display:grid;grid-template-columns:32px minmax(0,1fr) auto 16px;align-items:center;gap:12px;padding:16px 24px;border:0;border-top:1px solid var(--bd);background:none;color:var(--tx);font:inherit;text-align:left;cursor:pointer;width:100%}
.gl:first-child{border-top:0}
.gl:hover{background:var(--l2)}
.gl:hover .gc{color:var(--link)}
.gl:focus-visible{outline:2px solid var(--ac);outline-offset:-2px}
.gi{width:32px;height:32px;border-radius:var(--rs);background:var(--l2);display:grid;place-items:center;color:var(--tx2)}
.gi .ic{width:16px;height:16px}
.gk{display:flex;flex-direction:column;min-width:0;font-size:15px}
.gk small{font-size:13px;color:var(--tx3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.gv{font:400 21px/29px var(--sans);font-variant-numeric:tabular-nums;white-space:nowrap}
.gv small{font-size:13px;color:var(--tx3)}
.gc{width:14px;height:14px;color:var(--tx3)}
.gbar{grid-column:2/4;height:3px;background:var(--bd);border-radius:2px;overflow:hidden;margin-top:-4px}
.gbar i{display:block;height:100%;background:var(--ac)}

#deprows tr,#readyrows tr[data-side]{cursor:pointer}#deprows td.r{text-align:right}
.chat-controls{gap:8px}
.chat-controls .seg{gap:0;border:1px solid var(--bdi);border-radius:var(--rs);overflow:hidden;height:32px}
.chat-controls .seg[hidden]{display:none}
.chat-controls .seg button{padding:0 14px;height:30px;font-size:14px;border:0;border-left:1px solid var(--bdi);color:var(--tx);font-weight:400}
.chat-controls .seg button:first-child{border-left:0}
.chat-controls .seg button:hover{background:var(--l2)}
.chat-controls .seg button[aria-pressed=true]{background:var(--accent);color:#fff;font-weight:400;border-bottom:0}
.chat-controls .btn.small{min-height:32px;padding:0 12px;font-size:14px}
#chat-close{color:#da1e28;border-color:#da1e28}#chat-close:hover{background:#da1e28;color:#fff}.evres label{display:inline-flex;align-items:center;gap:6px;margin-right:16px}.evres label .tip{margin:0}#depsec,#readysec,#evsec,#cmpsec{margin-top:24px}#evjobsec{margin-bottom:24px}#evjobsec+#evsec,#evjobsec[hidden]+#evsec{margin-top:0}
:is(#depsec,#readysec,#evsec,#evjobsec,#cmpsec) td.num{font:inherit;font-variant-numeric:tabular-nums;text-align:right}:is(#depsec,#readysec,#evsec,#evjobsec,#cmpsec) th.num{text-align:right}
:is(#depsec,#readysec,#evsec,#evjobsec) tbody tr:last-child td{border-bottom:0}:is(#depsec,#readysec,#evsec,#evjobsec) th:first-child:not(.cb),:is(#depsec,#readysec,#evsec,#evjobsec) td:first-child:not(.cb){padding-left:24px}
.mtab td .two{display:block;overflow:hidden;text-overflow:ellipsis}#evsec td{height:64px}#evsec td.cb{padding-left:24px}#evsec th.cb{padding-left:24px}.dt:is(#evjobsec,#depsec) :is(th.c-jid,td.jidc){padding-left:16px!important;width:auto}.dt:is(#evjobsec,#depsec) td.jidc .jcp{margin-left:6px}.evn{display:inline-block;min-width:44px;font-variant-numeric:tabular-nums}div.xempty{padding:48px 24px!important}#evjobsec:not([hidden])~#cmpempty{margin-top:24px}.evhint{margin-left:auto;align-self:center;color:var(--tx3)}
.cmpkey{margin-left:auto;display:inline-flex;align-items:center;gap:6px}.cmpkey i{display:inline-block}.cmpkey .k1{width:18px;height:8px;border-radius:2px;background:var(--viz)}.cmpkey .k2{width:2px;height:14px;background:var(--tx);margin-left:12px}
#cmpsec table{table-layout:fixed;min-width:var(--cmpw,0)}#cmpsec th{height:auto;padding:12px 16px;white-space:normal;vertical-align:bottom}#cmpsec th small{display:block;font-weight:400;color:var(--tx3);font-size:13px}#cmpsec tr>:first-child{padding-left:24px}#cmpsec tr>:last-child{padding-right:24px}#cmpsec tbody tr{cursor:default}#cmpsec tbody tr:last-child td{border-bottom:0}
.cbar{display:grid;grid-template-columns:minmax(60px,1fr) 44px 48px;align-items:center;gap:10px;font-variant-numeric:tabular-nums}.cbar .t{position:relative;height:10px;border-radius:2px;background:var(--l3)}.cbar .t i{position:absolute;left:0;top:0;bottom:0;border-radius:2px;background:var(--viz)}.cbar .t u{position:absolute;top:-4px;bottom:-4px;width:2px;margin-left:-1px;background:var(--tx)}.cbar b{font-weight:400;text-align:right}.cbar b.hi{font-weight:600}.cbar>span:last-child{text-align:right;font-size:13px}
.play{display:grid;grid-template-columns:304px minmax(0,1fr);height:clamp(480px,calc(100vh - 190px),760px)}.play[hidden]{display:none}
.pside{border-right:1px solid var(--bd);padding:16px 0;overflow:auto;display:flex;flex-direction:column}.pside h2{font:600 15px/23px var(--sans);margin:0 0 8px;padding:0 24px}.pside h2:not(:first-child){margin-top:20px;padding-top:16px;border-top:1px solid var(--bd)}
.epi{display:flex;align-items:center;gap:8px;padding:0 24px 0 0;border-left:2px solid transparent}.epi.on{background:var(--sel);border-left-color:#1677ff}.epi:not(.on):hover{background:var(--hov)}.epi>button{all:unset;flex:1;min-width:0;padding:10px 0 10px 22px;cursor:pointer;line-height:20px}.epi>button:focus-visible{outline:2px solid var(--ac);outline-offset:-2px}.epi>button:disabled{cursor:default}.epi b,.epi span{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.epi b{font-weight:500}.epi button span{font-size:13px;color:var(--tx3)}.epi label{display:inline-flex;align-items:center;gap:6px;font-size:13px;color:var(--tx2);cursor:pointer;flex:none}
.pstart{padding:12px 24px 0;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px}.pstart .sub{grid-column:1/-1;margin:0}.pside select{height:32px;min-width:0;width:100%;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);color:var(--tx);padding:0 8px;font:inherit;font-size:14px}.pstart .btn{min-height:32px}
.pset{padding:0 24px;display:grid;gap:6px}.pset label{display:flex;justify-content:space-between;color:var(--tx2);font-size:14px}.pset input[type=range]{width:100%;margin:0 0 10px;accent-color:#1677ff}
.pmain{display:flex;flex-direction:column;min-width:0;min-height:0}.pmain .msgs{flex:1;min-height:0}.msgs:empty::before{content:"Ask a question to try the model.";margin:auto;color:var(--tx3)}.ptitle{min-width:0;display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.ptitle b{font:600 17px/25px var(--sans)}
.pstats{display:flex;flex-wrap:wrap;gap:4px 28px;margin:0;padding:10px 24px;border-bottom:1px solid var(--bd);font-size:14px}.pstats:empty{display:none}.pstats div{display:flex;gap:6px}.pstats dt{color:var(--tx3)}.pstats dd{margin:0;color:var(--tx);font-variant-numeric:tabular-nums}
@media (max-width:1180px){.play{grid-template-columns:256px minmax(0,1fr)}}
#readyrows td.r{text-align:right}
/* uploads from this computer */
.upchk{list-style:none;margin:10px 0 0;padding:0;display:grid;gap:4px;font-size:14px}.upchk li{display:flex;gap:8px;align-items:center}
.upchk .ic{width:14px;height:14px;flex:none}.upchk .ok .ic{color:var(--ok)}.upchk .no .ic{color:var(--bad)}.upchk .warn .ic{color:var(--tx3)}
.upwhy{margin-top:8px;color:var(--bad);font-size:14px}
.updrop a,.updrop b{color:var(--link,#0f62fe);font-weight:400;text-decoration:none}.updrop a:hover,.updrop b:hover{text-decoration:underline}
.updrop{display:block;width:100%;box-sizing:border-box;border:1px dashed var(--bdi);border-radius:var(--rs);padding:20px;text-align:center;color:var(--tx2);background:var(--l2);cursor:pointer}
.updrop.over{border-color:#4096ff;background:rgba(5,145,255,.06)}
.updrop b{color:var(--link);font-weight:400}
.upsum{margin-top:8px;font-size:14px;color:var(--tx2)}
.upbig{margin-top:12px;padding:12px;border-left:3px solid var(--warn,#faad14);background:var(--l2);font-size:14px;line-height:20px}
.upbig code{display:block;margin-top:6px;padding:8px;background:var(--l1);font:13px/19px var(--mono);overflow-wrap:anywhere;user-select:all}
#uptray{position:fixed;right:24px;bottom:24px;z-index:70;width:340px;background:var(--l1);border:1px solid var(--bd);border-radius:var(--rs);box-shadow:0 6px 16px rgba(0,0,0,.08),0 3px 6px -4px rgba(0,0,0,.12);padding:12px 16px;font-size:14px}
#uptray .r{display:flex;justify-content:space-between;gap:12px;align-items:center}
#uptray .r b{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#uptray .bar{height:4px;background:var(--bd);margin:8px 0 6px;border-radius:2px;overflow:hidden}
#uptray .bar i{display:block;height:100%;background:var(--ac);transition:width .3s}
#uptray .m{color:var(--tx2)}
#uptray .err{color:var(--bad)}
#uptray .acts{display:flex;gap:8px;justify-content:flex-end;margin-top:8px}
#uptray .r .tcheck{width:18px;height:18px;margin-right:4px;vertical-align:-4px}
#uptray.done .bar i{background:#42be65}

.pgz{display:flex;align-items:center;gap:8px;white-space:nowrap}
.hcard .pg{padding:0 16px;height:56px}
#pgz{padding:0}
.pgz select{height:32px;padding:0 8px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);color:var(--tx);font:inherit;cursor:pointer}
.pgz select:hover{border-color:#4096ff}
.sx{all:unset;cursor:pointer;color:var(--tx3);width:18px;height:18px;display:grid;place-items:center;font-size:17px;line-height:1;flex:none}
.sx:hover{color:var(--tx)}
.sx:focus-visible{outline:2px solid var(--ac)}
.fclr{all:unset;cursor:pointer;color:var(--link);font-size:15px;white-space:nowrap;padding:0 8px;align-self:center}
.fclr:hover{color:#4096ff}
.fclr:focus-visible{outline:2px solid var(--ac)}
.sx[hidden],.fclr[hidden]{display:none}
.hgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:start}
.hcol{display:flex;flex-direction:column;gap:24px;min-width:0}
.hstrip{display:flex;background:var(--l1);border-radius:var(--r);box-shadow:var(--sh);margin:0 0 24px;overflow:hidden}
.hstrip button,.hstrip>div{flex:1;min-width:0;display:flex;flex-direction:column;gap:4px;padding:20px 24px;border:0;background:none;text-align:left;color:var(--tx);font:inherit;cursor:pointer;border-left:1px solid var(--bd)}
.hstrip>:first-child{border-left:0}.hstrip button:hover{background:var(--l2)}
.hstrip .k{font-size:14px;color:var(--tx3)}.hstrip .v{font:400 27px/33px var(--sans)}.hstrip .v small{font-size:14px;color:var(--tx3);margin-left:4px}
.hstrip .v.bad{color:var(--badc)}
.hnext li{align-items:flex-start}.hnext .hm b{white-space:normal}.hnext .hm span{white-space:normal}
.hmore{padding:12px 24px;font-size:14px;color:var(--tx3);border-top:1px solid var(--bd)}.hmore button{border:0;background:none;color:var(--link);padding:0;cursor:pointer;font:inherit}
.hlist{margin:0;padding:0;list-style:none}
.hlist li{display:flex;align-items:center;gap:14px;padding:16px 24px;border-bottom:1px solid var(--bd);cursor:pointer;min-width:0}
.hlist li:last-child{border-bottom:0}.hlist li:hover{background:var(--l2)}
.hlist .hm{flex:1;min-width:0}.hlist .hm b{display:block;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hlist .hm span{display:block;font-size:13px;color:var(--tx3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hlist .hr{font-size:13px;color:var(--tx3);white-space:nowrap}
.hlist .btn{flex-shrink:0}
.hlist li>svg{width:16px;height:16px;flex-shrink:0}
.hlist li>.st{flex:0 0 92px;justify-content:flex-start;white-space:nowrap}
.hcount{display:inline-block;min-width:22px;padding:0 7px;margin-left:6px;border-radius:11px;font:600 13px/21px var(--sans);text-align:center;vertical-align:2px;background:var(--badc);color:#fff}
.hcount:empty{display:none}.hcount.live{background:var(--ac)}
.hlist .hm b span.htag{display:inline-block;vertical-align:1px}
.hok{display:flex;align-items:center;gap:10px;padding:22px 24px;color:var(--tx2)}.hok svg{width:20px;height:20px;flex-shrink:0}
.hbar{display:block;height:4px;background:var(--l3);border-radius:2px;margin-top:6px;overflow:hidden}.hbar i{display:block;height:100%;background:var(--ac);border-radius:2px}
.hbar.q i{background:var(--tx3)}
.htag{display:inline-block;padding:0 6px;margin-right:6px;border-radius:3px;font-size:12px;line-height:18px;font-weight:500}
.htag.m{background:var(--acs);color:var(--ac)}.htag.d{background:#f6ffed;color:#389e0d}
:root[data-theme=dark] .htag.d{background:#162312;color:#73d13d}
.htable tbody tr[data-side]{cursor:pointer}
.htable{width:100%;border-collapse:collapse}
.htable th{background:var(--th);text-align:left;font-weight:600;padding:12px 24px;border-bottom:1px solid var(--bd);font-size:15px;color:var(--tx)}
.htable td{padding:12px 24px;border-bottom:1px solid var(--bd);color:var(--tx);font-size:15px}
.htable tr:last-child td{border-bottom:0}
.htable tbody tr:hover td{background:var(--l2)}
.htable .num{text-align:right;font-family:var(--sans)}
.htable a{color:var(--link)}.htable .muted{color:var(--tx3)}
.hempty{padding:32px 24px;color:var(--tx3)}
.alist{display:block}
.alist .mi.acard{display:flex;align-items:center;gap:12px;min-height:0;padding:14px 24px;border-radius:0;background:none;box-shadow:none!important;border:0;border-bottom:1px solid var(--bd)}
.alist .mi.acard:last-child{border-bottom:0}
.alist .mi.acard:hover{background:var(--l2)}
.alist .mi.acard::after{content:"\203A";position:static;margin-left:auto;font-size:21px;line-height:1;color:var(--tx3)}
.alist .mi.acard .mic,.alist .mi-main .mic{display:grid;width:20px;height:20px;background:none;color:var(--tx2);border-radius:0}
.alist .mic svg{width:18px;height:18px}
.alist .mt{display:flex;flex-direction:column;min-width:0}
.alist .mt b{font-size:15px;font-weight:600;color:var(--tx)}
.alist .mt span{font-size:14px;color:var(--tx3);margin-top:2px;white-space:normal}
.alist .mi-two{flex-direction:row!important;align-items:center!important}
.alist .mi-two::after{display:none}
.alist .mi-main{display:flex;align-items:center;gap:12px;flex:1;min-width:0;color:inherit}
.alist .mi-sub{font-size:14px;color:var(--link);white-space:nowrap;margin:0}
@media (max-width:1240px){.hgrid{grid-template-columns:1fr}}
.hstats{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))!important}
.hstats .v{white-space:nowrap;height:38px}
.hstats .s,.hstats .v+.s{margin-top:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.alist .mi-two{flex-direction:column!important;align-items:stretch!important;gap:2px}
.alist .mi-sub{padding-left:32px}
[data-view=train] #runsec>h2{display:none}
.phead.phbtn{display:flex;align-items:flex-end;justify-content:space-between;gap:24px}
.phead.phbtn{flex-wrap:wrap;row-gap:0}.phead.phbtn::before{flex-basis:100%}
.phact{display:flex;gap:8px;flex-shrink:0}
.pop .xmi.unread{background:var(--sider-on,#e6f4ff)}.pop .xmi.unread:hover{filter:brightness(.98)}
.clbar{display:flex;flex:1;min-width:100px;max-width:200px;height:8px;border-radius:4px;overflow:hidden;background:var(--bd)}.clbar i{display:block;height:100%}.clbar .f{background:var(--ok,#52c41a)}.clbar .b{background:var(--bdi)}.clbar .d{background:#ff4d4f}.phact .ic.chev{width:12px;height:12px;margin-left:6px;vertical-align:-1px}
.ni.planned{cursor:default}.ni.planned:hover{background:none}.ni.planned .nl{flex:1}
[data-view=datasets] #datasec>h2{display:none}
.pathpop{position:fixed;z-index:1000;max-height:280px;overflow:auto;background:var(--l1);border:0;border-radius:var(--r,8px);box-shadow:var(--shadow-2);padding:4px;font:15px var(--sans);margin:0}
.pathpop .po{display:flex;align-items:baseline;gap:12px;padding:6px 12px;border-radius:4px;color:var(--tx2);line-height:22px}
.pathpop .po b{color:var(--tx);font-weight:600}
.pathpop .po .pt{margin-left:auto;font-size:13px;color:var(--tx3);overflow:hidden;text-overflow:ellipsis;flex:0 1 auto}
.pathpop .po:hover{background:var(--l2);color:var(--tx)}
.pathpop .po.on{background:var(--sel);color:var(--tx)}
.pathpop.mono{font:14px var(--mono)}
/* side menu: Ant Design's light menu (white, thin line, the current page in light blue); dark theme keeps a dark menu */
:root{--sider:#fff;--sider-tx:rgba(0,0,0,.88);--sider-hi:#1677ff;--sider-sub:#fff;--sider-hov:rgba(0,0,0,.04);--sider-on:#e6f4ff;--sider-ontx:#1677ff;--sider-bd:#f0f0f0;--sider-dim:rgba(0,0,0,.45)}
:root[data-theme=dark]{--sider:#141414;--sider-tx:rgba(255,255,255,.75);--sider-hi:#fff;--sider-sub:#141414;--sider-hov:rgba(255,255,255,.06);--sider-on:#111a2c;--sider-ontx:#3c89e8;--sider-bd:#303030;--sider-dim:rgba(255,255,255,.45)}
#sidenav{background:var(--sider);color:var(--sider-tx);border-right:1px solid var(--sider-bd)}
.ngh,.ni,.ni.topi{color:var(--sider-tx)}
.ngh:hover,.ni:hover{background:var(--sider-hov);color:var(--sider-tx)}
.items>div{background:var(--sider-sub)}
.ni.on,.ni.topi.on{background:var(--sider-on);color:var(--sider-ontx);font-weight:500}
.ngh{font-weight:500}
.nsep{background:var(--sider-bd)}
.nfoot{border-top:1px solid var(--sider-bd);color:var(--sider-dim)}
.nfoot a{color:var(--link)}
.ni .tag,.ngh .tag{background:var(--l2);color:var(--tx3);border:1px solid var(--bdi)}
/* every text box, list and note in the page and the dialogs: one size, one border, one focus ring (Ant Design inputs) */
dialog :is(input[type=text],input[type=password],input[type=number],input[type=search],input[type=url],input:not([type]),select,textarea),
.view :is(.srow,.fld,.dlrow,.tools,.composer) :is(input[type=text],input[type=password],input[type=number],input:not([type]),select,textarea){
  box-sizing:border-box;min-height:32px;padding:4px 11px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);color:var(--tx);
  font:15px/23px var(--sans);box-shadow:none;transition:border-color .2s,box-shadow .2s;vertical-align:middle}
dialog :is(input,select,textarea):hover{border-color:#4096ff}
dialog :is(input,select,textarea):focus,.view :is(.srow,.fld,.dlrow,.tools,.composer) :is(input,select,textarea):focus{outline:0;border-color:#4096ff;box-shadow:0 0 0 2px rgba(5,145,255,.1)}
dialog textarea{min-height:76px;resize:vertical}
dialog input::placeholder,dialog textarea::placeholder{color:var(--tx3)}
dialog .dlrow{display:flex;flex-direction:column;gap:6px;margin:0 0 16px}
dialog .dlrow input{width:100%}
dialog .dlrow label,dialog label.lbl{font-weight:500}
dialog .chips{gap:8px}
dialog .chips label.muted{display:flex;align-items:center;gap:8px}
dialog .chips label.muted{white-space:nowrap}dialog .chips label.muted>input{flex:1;min-width:0}
/* Home fits the screen: compact top row, charts take the rest of the height */
.view[data-view=overview]:not([hidden]){display:flex;flex-direction:column;height:calc(100vh - 49px - 48px);min-height:600px}
.view[data-view=overview] .phead{margin-bottom:16px}
.view[data-view=overview] .hgrid.h3{flex:none;align-items:stretch}
@media (min-width:1100px) and (max-width:1400px){.view[data-view=overview] .hgrid.h3{grid-template-columns:minmax(250px,.85fr) minmax(0,1fr) minmax(0,1fr)}.view[data-view=overview] .hgrid.h3>:first-child{grid-column:auto}.view[data-view=overview] .hgrid.h3 .glance{display:flex}}
.view[data-view=overview] .hgrid.h3>.hcard{display:flex;flex-direction:column}
.view[data-view=overview] .hgrid.h3>.hcard>[id^=pg-]{margin-top:auto}
.view[data-view=overview] #sumrow{flex:1;display:flex;flex-direction:column}
.view[data-view=overview] #sumrow .gl{flex:1}
.view[data-view=overview] .hch{padding:12px 24px}
.view[data-view=overview] .gl{padding:10px 24px}
.view[data-view=overview] .hlist li{padding:10px 24px}
.view[data-view=overview] .hcard .pg{height:48px}
.view[data-view=overview] .hgrid.h2c{flex:1;min-height:0;margin-top:16px;grid-template-rows:minmax(0,1fr);align-items:stretch}
.view[data-view=overview] .vcard{display:flex;flex-direction:column;min-height:0;position:relative}
.view[data-view=overview] .vbody{flex:1;min-height:0;overflow:hidden}
.view[data-view=overview] .vbody .empty{height:100%}
.tgl{display:inline-flex;align-items:center;gap:8px;font-size:15px;color:var(--tx);cursor:pointer;user-select:none}.tgl input{position:absolute;opacity:0;width:1px;height:1px}
.tgl-t{position:relative;width:48px;height:24px;border-radius:12px;background:var(--bdi,#8d8d8d);transition:background .1s}.tgl-t::after{content:"";position:absolute;top:3px;left:3px;width:18px;height:18px;border-radius:50%;background:#fff;transition:transform .1s}
.pop .psets{display:flex;flex-direction:column;gap:2px;padding:0 0 4px}
.pop .psets .tgl{display:flex;justify-content:space-between;flex-direction:row-reverse;gap:16px;padding:8px 16px;font-size:15px}
.pop .psets .tgl:hover{background:var(--hov,rgba(141,141,141,.12))}
.pop .psets .tgl-t{flex:none;width:40px;height:20px;border-radius:10px}.pop .psets .tgl-t::after{top:2px;left:2px;width:16px;height:16px}
.pop .psets .tgl input:checked+.tgl-t::after{transform:translateX(20px)}
.pop .psets .pslink{align-self:flex-start;margin:4px 16px 0;padding:0;border:0;background:none;color:var(--link,#0f62fe);font:inherit;font-size:15px;cursor:pointer}.pop .psets .pslink:hover{text-decoration:underline}
html.calm *,html.calm *::before,html.calm *::after{animation-duration:0s!important;animation-delay:0s!important;transition-duration:0s!important}
.tgl input:checked+.tgl-t{background:#24a148}.tgl input:checked+.tgl-t::after{transform:translateX(24px)}.tgl input:focus-visible+.tgl-t{outline:2px solid var(--focus,#0f62fe);outline-offset:2px}
#home-vis[hidden]{display:none!important}
.holdb{position:relative;overflow:hidden;isolation:isolate}.holdb::before{content:"";position:absolute;inset:0;z-index:-1;background:rgba(218,30,40,.22);transform:scaleX(0);transform-origin:left}
.holdb.holding::before{transform:scaleX(1);transition:transform 1s linear}
.holdb.holdok::before{background:rgba(15,98,254,.22)}.xbtn:not(.x2).holdok::before,.btn.primary.holdok::before{background:rgba(255,255,255,.35)}
.bspin{display:inline-block;width:12px;height:12px;margin-right:8px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;vertical-align:-2px;animation:bspin .7s linear infinite}
@keyframes bspin{to{transform:rotate(360deg)}}@media (prefers-reduced-motion:reduce){.bspin{animation-duration:2s}}
::view-transition-old(root),::view-transition-new(root){animation:none;mix-blend-mode:normal}
odo-w{display:inline-block;line-height:1.15em;white-space:nowrap;font-family:inherit;font-size:inherit;font-weight:inherit;color:inherit}odo-d{display:inline-block;font:inherit;font-variant-numeric:tabular-nums;height:1.15em;line-height:1.15em;overflow:hidden;vertical-align:top}
odo-s{display:block;transition:transform .6s cubic-bezier(.2,0,.38,.9)}odo-s>i{display:block;font-style:normal;height:1.15em}
@media (prefers-reduced-motion:reduce){odo-s{transition:none}}

.skel{position:absolute;left:0;right:0;bottom:0;z-index:40;padding:24px;display:flex;flex-direction:column;gap:16px;overflow:hidden;pointer-events:none;transition:opacity .2s ease}
.skel.out{opacity:0}.skel .sr{display:flex;gap:24px;align-items:center}.skel .sc{background:var(--l1);border:1px solid var(--bd);padding:16px 24px;display:flex;flex-direction:column;gap:14px}
.skel i{display:block;height:12px;flex:1;border-radius:4px;background:linear-gradient(90deg,var(--l2) 25%,var(--hov) 50%,var(--l2) 75%);background-size:200% 100%;animation:skw 1.2s linear infinite}
.skel i.lb{flex:none;width:120px;height:10px}.skel i.in{height:32px}.skel i.hd{flex:none;width:30%;height:18px}.skel i.s{flex:.4}
@keyframes skw{from{background-position:200% 0}to{background-position:-200% 0}}@media (prefers-reduced-motion:reduce){.skel i{animation:none}.skel{transition:none}}
.bhead{display:flex;align-items:center;justify-content:space-between}.blink{border:0;background:none;color:var(--link);font:inherit;font-size:14px;cursor:pointer;padding:0;text-transform:none;letter-spacing:0}
.bnote{position:relative;overflow:hidden;touch-action:pan-y;user-select:none}.bnote.swiping{cursor:grabbing}
.bnote .bx{position:absolute;right:8px;top:8px;z-index:2;width:24px;height:24px;border:0;border-radius:4px;background:none;color:var(--tx3);font-size:19px;line-height:1;cursor:pointer;opacity:0;transition:opacity .1s}
.bnote:hover .bx,.bnote .bx:focus-visible{opacity:1}.bnote .bx:hover{background:var(--hov);color:var(--tx)}.bnote .xmi{padding-right:40px}
#toast .tcheck,#uptray .tcheck{flex:none;width:22px;height:22px;margin-right:10px;vertical-align:-6px;fill:none;stroke:#42be65;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
#toast .tcheck circle,#uptray .tcheck circle{stroke-dasharray:63;stroke-dashoffset:63;animation:tdraw .4s cubic-bezier(.2,0,.38,.9) forwards}
#toast .tcheck path,#uptray .tcheck path{stroke-width:2.4;stroke-dasharray:16;stroke-dashoffset:16;animation:tdraw .3s cubic-bezier(.2,0,.38,.9) .35s forwards}
@keyframes tdraw{to{stroke-dashoffset:0}}@media (prefers-reduced-motion:reduce){#toast .tcheck *,#uptray .tcheck *{animation:none;stroke-dashoffset:0}}
#theme.tsw{width:auto;padding:0 8px}
.tst{position:relative;display:block;width:44px;height:24px;border-radius:12px;background:#e0e0e0;box-shadow:inset 0 0 0 1px rgba(0,0,0,.08);transition:background .25s ease}
.tsk{position:absolute;top:2px;left:2px;width:20px;height:20px;border-radius:50%;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.25);display:flex;align-items:center;justify-content:center;color:#f1c21b;transition:transform .25s cubic-bezier(.2,0,.38,.9),background .25s,color .25s}
.tsk svg,.tsk .ic{width:14px;height:14px}
#theme[aria-checked=true] .tst{background:#393939;box-shadow:inset 0 0 0 1px rgba(255,255,255,.12)}
#theme[aria-checked=true] .tsk{transform:translateX(20px);background:#161616;color:#a6c8ff}
@media (prefers-reduced-motion:reduce){.tst,.tsk{transition:none}}
.phead :is(.btn,.xbtn){transition:transform .25s cubic-bezier(.2,0,.38,.9),background-color .1s,border-color .1s,box-shadow .1s;will-change:transform}
.phead :is(.btn,.xbtn).mag{transition:transform .08s linear,background-color .1s,border-color .1s}
@media (prefers-reduced-motion:reduce){.phead :is(.btn,.xbtn){transition:none;transform:none!important}}
.vhead{display:flex;align-items:center;gap:16px}.vsel{height:32px;max-width:220px;padding:0 8px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);color:var(--tx);font:inherit;font-size:14px;cursor:pointer}
.dprog{display:block;margin-top:2px;font-size:14px;color:var(--tx2)}.dprog:empty{display:none}
.pg[hidden]{display:none!important}
#rpanel .dlcard table{max-width:100%}#rpanel .dlcard td{white-space:normal;overflow-wrap:anywhere}#rpanel .dlcard td.muted{white-space:nowrap;overflow-wrap:normal}   /* long folders wrap inside the panel */
.mbig{position:fixed;inset:0;z-index:1000;display:grid;place-items:center;background:rgba(0,0,0,.6)}
.mbig .mbox{background:var(--l1);color:var(--tx);border-radius:var(--rs);box-shadow:0 8px 32px rgba(0,0,0,.35);min-width:360px;max-width:92%;max-height:90%;display:flex;flex-direction:column;overflow:hidden}
.mbig .mhd{display:flex;align-items:center;gap:8px;padding:10px 12px 10px 16px;border-bottom:1px solid var(--bd)}.mbig .mhd .grow{flex:1}.mbig .mhd b{font-weight:600}
.mbig .mbody{padding:16px;display:flex;flex-direction:column;align-items:center;gap:8px;overflow:auto;min-height:80px;justify-content:center}
.mbig .mbody img{max-width:100%;max-height:70vh;object-fit:contain}.mbig .mbody audio{width:420px;max-width:100%}.mbig .mbody video{max-width:100%;max-height:70vh;background:#000}
.mbig .mcap{font-size:13px;color:var(--tx3)}.mbig .note-card{max-width:520px}
dialog#startbox{transition:width .2s ease}#startbox.withnodes{width:min(1400px,98vw)}#startbox.withnodes .dlgbody{display:grid;grid-template-columns:minmax(0,1fr) 400px;column-gap:24px;align-items:start}
#startbox.withnodes .dlgbody>*{grid-column:1}#startbox.withnodes #nodepane{grid-column:2;grid-row:1/span 9;position:sticky;top:0;animation:npin .2s ease}
@keyframes npin{from{opacity:0;transform:translateX(12px)}to{opacity:1;transform:none}}
#nodepane{border:1px solid var(--border);background:var(--surface);padding:14px 16px;max-height:calc(92vh - 170px);overflow:auto;font-size:14px;line-height:1.4}
#nodepane .nphd{display:flex;align-items:center;gap:8px;margin:-14px -16px 12px;padding:12px 16px;position:sticky;top:-14px;background:var(--surface);border-bottom:1px solid var(--border);z-index:1}#nodepane .nphd b{flex:1;font-size:15px}
#nodepane .npact{border:1px solid var(--border);border-left:3px solid var(--ac,#0f62fe);padding:10px 12px;margin-bottom:14px}
#nodepane .npt{display:flex;align-items:baseline;gap:8px;justify-content:space-between}#nodepane .mono{font-family:var(--mono);font-weight:600}
#nodepane .npstat{font-size:13px;color:var(--ac,#0f62fe)}#nodepane details{margin-top:8px}#nodepane summary{cursor:pointer;color:var(--tx2);user-select:none}
#nodepane summary .n{color:var(--tx3,#8d8d8d);margin-left:2px}
#nodepane .npn{display:grid;grid-template-columns:repeat(auto-fill,minmax(76px,1fr));gap:4px;margin-top:6px}
#nodepane .npn button,#nodepane .npn span{font:13px/1 var(--mono);padding:5px 4px;text-align:center;border:1px solid var(--border);background:var(--surface);color:var(--text)}
#nodepane .npn button{cursor:pointer}#nodepane .npn button:hover{border-color:var(--ac,#0f62fe)}
#nodepane .npn button[aria-pressed=true]{background:var(--ac,#0f62fe);border-color:var(--ac,#0f62fe);color:#fff}#nodepane .npn span{color:var(--tx3,#8d8d8d);border-style:dashed}
#nodepane .npg{font-size:13px;color:var(--tx2);margin:8px 0 2px}#nodepane .npoth .npg{margin:0 0 4px}
#nodepane .npr{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 0;border-top:1px solid var(--border)}#nodepane .npr.nofit .mono{color:var(--tx2)}
#brand.prod{padding-left:28px}.prod svg.xlogo{height:30px;width:auto;display:block;flex:none}
/* no breadcrumbs: more room for content */
.crumb,.view .phead::before{display:none!important;content:none!important}
.agrid:empty{display:none!important}
/* no subtitle under page titles, the title says it */
.view .phead>p,.view .phead>div>p,.ph .meta{display:none!important}
.view .phead>p#home-meta{display:block!important}   /* Home keeps the account and cluster */
.view .phead{padding-top:0!important;padding-bottom:12px!important;margin-bottom:12px!important}
.view .phead h1,.view .ph h1{margin-top:0!important}
.inner{padding-top:16px!important}
.view .ph{margin:0 0 12px!important}
.mxwrap{padding:16px 24px 0}
.mxbar{display:flex;gap:16px;align-items:center;justify-content:space-between;margin:0 0 8px;font-size:14px}
.mxbar select{font:inherit;height:32px;padding:0 8px;border:1px solid var(--bdi);border-radius:var(--rs);background:var(--l1);color:var(--tx)}
.mxmenu{position:relative}.mxmenu summary{cursor:pointer;color:var(--link,#0f62fe);list-style:none;height:32px;display:flex;align-items:center}.mxmenu summary::-webkit-details-marker{display:none}
.mxlist{position:absolute;right:0;top:34px;z-index:5;min-width:220px;background:var(--l1);border:1px solid var(--bd);box-shadow:0 4px 12px rgba(0,0,0,.12);display:flex;flex-direction:column;gap:2px;padding:8px 12px}
.mxpick{display:flex;gap:8px;align-items:center;min-height:28px;font-size:14px}
.mxchart{border-top:1px solid var(--bd);padding:14px 0 12px}
.mxhead{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;font-size:15px}.mxhead b{font-weight:600}
.mxplot{display:grid;grid-template-columns:44px minmax(0,1fr);column-gap:8px}
.mxy{display:flex;flex-direction:column;justify-content:space-between;align-items:flex-end;height:110px;font-size:12px;color:var(--tx3);font-variant-numeric:tabular-nums}
.mxsvg{width:100%;height:110px;display:block;overflow:visible}
.mxgrid{stroke:var(--bd);stroke-width:1;vector-effect:non-scaling-stroke}.mxaxis{stroke:var(--bdi);stroke-width:1;vector-effect:non-scaling-stroke}
.mxx{grid-column:2;display:flex;justify-content:space-between;font-size:12px;color:var(--tx3);margin-top:4px}
.mxlegend{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 20px;font-size:13px;margin:10px 0 0 52px}
.mxkey{display:flex;align-items:center;gap:6px;min-width:0}.mxkey .nm{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--tx2)}.mxkey b{font-variant-numeric:tabular-nums;font-weight:600}
.mxkey i{flex:none;width:12px;height:3px;border-radius:2px}
.mxempty{padding:14px 0 14px 52px}
.mxnote{font-size:13px;margin:12px 0 0}
/* How it runs: the job drawn from its settings, full width */
.flbtn{display:flex;width:max-content;align-items:center;gap:6px;margin-top:12px;height:32px;padding:0 12px;border:1px solid var(--bds,#8d8d8d);background:transparent;color:var(--tx);font:inherit;font-size:14px;cursor:pointer}
.flbtn:hover{background:var(--hov)}.flbtn .ic{width:16px;height:16px}
.flowv{display:none}
body.flowon .flowv{display:block}
body.flowon #jobs>:not(.flowv){display:none!important}
body.flowon #panel{display:none!important}
body.flowon .content{padding-right:0!important}
.flbar{display:flex;align-items:center;gap:16px;margin:4px 0 16px}.flbar h1{margin:0;font-size:24px;line-height:32px;font-weight:400}.flbar p{margin:0;color:var(--tx2)}
#flback{display:inline-flex;align-items:center;gap:4px}
.flcard{background:var(--l1);border:1px solid var(--bd);padding:16px 20px 12px;margin-bottom:16px;overflow-x:auto}
.flh{display:flex;align-items:baseline;gap:12px;margin-bottom:8px;flex-wrap:wrap}.flh b{font-size:17px;font-weight:600}.flh span{color:var(--tx2);font-size:14px}
.flnone{margin:0;color:var(--tx2)}
svg.fl{display:block;width:100%;height:auto;min-width:1100px;--fbx:#fff;--fgr:#f4f4f4;--fln:#8d8d8d;--fln2:#c6c6c6;--fpu:#e8daff;--fpe:#be95ff;--fpl:#f6f2ff;--facs:#d0e2ff;--ftl0:#d9fbfb;--ftl2:#9ef0f0;--fgrs:#defbe6;--ftx:#161616;--ftx2:#525252;--fgr0:#e0e0e0}
:root[data-theme=dark] svg.fl{--fbx:#262626;--fgr:#1f1f1f;--fln:#8d8d8d;--fln2:#525252;--fpu:#31135e;--fpe:#6929c4;--fpl:#1c0f30;--facs:#002d9c;--ftl0:#022b30;--ftl2:#005d5d;--fgrs:#044317;--ftx:#f4f4f4;--ftx2:#c6c6c6;--fgr0:#393939}
svg.fl text{font-family:var(--sans);fill:var(--ftx)}
svg.fl .t{font-size:13px;font-weight:600}svg.fl .s{font-size:11.5px;fill:var(--ftx2)}svg.fl .m,svg.fl .mono10 text{font-family:var(--mono,ui-monospace,monospace);font-size:11px;fill:var(--ftx2)}
svg.fl .k{font-size:13px;font-weight:600;fill:var(--ftx2)}svg.fl text.w{fill:#fff}
svg.fl .fbx{fill:var(--fbx);stroke:var(--fln)}svg.fl .fgr{fill:var(--fgr);stroke:var(--fln2)}svg.fl .fgr0{fill:var(--fgr0)}
svg.fl .fpu{fill:var(--fpu);stroke:#8a3ffc;stroke-width:.6}svg.fl .fpd{fill:#8a3ffc}svg.fl .fpe{fill:var(--fpe)}svg.fl .fpl{fill:var(--fpl);stroke:var(--fpe);stroke-width:.6}
svg.fl .facc{fill:#0f62fe}svg.fl .facs{fill:var(--facs)}svg.fl .facs0{fill:var(--facs);stroke:#0f62fe;stroke-width:.6}
svg.fl .fteal{fill:#009d9a}svg.fl .fgrn{fill:#24a148}svg.fl .ftl{fill:var(--ftl0);stroke:#009d9a}svg.fl .ftl2{fill:var(--ftl2);stroke:#009d9a}svg.fl .ftl0{fill:var(--ftl0)}svg.fl .ftl0b{fill:var(--ftl0);stroke:#009d9a}svg.fl .ftll{stroke:#009d9a}
svg.fl .fgrs{fill:var(--fgrs);stroke:#24a148}svg.fl .fgline{fill:none;stroke:#24a148;stroke-width:2}
svg.fl .fa{stroke:var(--fln);stroke-width:1.4;fill:none}svg.fl .fa2{stroke:#0f62fe;stroke-width:1.5;fill:none}svg.fl .fpa path{stroke:#8a3ffc;stroke-width:1.2;fill:none}svg.fl .fteals{stroke:#009d9a;stroke-width:1.4;fill:none}
svg.fl .fmk{fill:var(--fln)}svg.fl .fmk2{fill:#0f62fe}svg.fl .fln2{stroke:var(--fln2)}svg.fl .fpbx{fill:var(--fbx);stroke:#8a3ffc;stroke-width:1.2}
svg.fl .fring0{fill:none;stroke:var(--facs);stroke-width:10}svg.fl .fring{fill:none;stroke:#0f62fe;stroke-width:10}svg.fl .fcurve{fill:none;stroke:#0f62fe;stroke-width:2}
svg.fl .fhat{fill:url(#flhat)}svg.fl .fhb{fill:var(--fgr0)}svg.fl .fhl{stroke:var(--fln);stroke-width:2}
/* side menu: icons only (button at the top left), and by itself while a details panel is open */
.nhome{display:flex;align-items:center}.nhome .ni{flex:1;min-width:0;width:auto}
header.shell .search{margin-left:24px}
.card.tablebox{padding:0}.card.tablebox th:first-child,.card.tablebox td:first-child{padding-left:20px}.card.tablebox th:last-child,.card.tablebox td:last-child{padding-right:20px}
.nfoot{font-size:12px;letter-spacing:0}
.nfoot .dot{border-radius:50%}
.dt th.c-jid,.dt td.jidc{width:300px;padding-left:72px!important}.dt th.c-el,.dt td.c-el{width:120px}.dt td.jidc .jcp{margin-left:88px}.dt th.c-prog{width:30%}.dt td.c-prog .sb{font-size:inherit;color:var(--tx2)}
.card.tablebox .pg{padding-left:20px!important;padding-right:20px!important}
.nrail{position:fixed;top:64px;left:calc(var(--navw,208px) - 12px);z-index:25;width:24px;height:24px;padding:0;display:grid;place-items:center;border:1px solid var(--bd);border-radius:50%;background:var(--l1);color:var(--tx2);cursor:pointer;
  box-shadow:0 1px 3px rgba(0,0,0,.12);transition:left .2s cubic-bezier(.2,0,.38,.9),color .15s,border-color .15s,box-shadow .15s}
.nrail:hover{color:var(--accent,#0f62fe);border-color:var(--accent,#0f62fe);box-shadow:0 2px 6px rgba(0,0,0,.18)}
.nrail:focus-visible{outline:2px solid var(--accent,#0f62fe);outline-offset:2px}
.nrail .rico{width:14px;height:14px;overflow:visible}
.nrail .rfr{fill:none;stroke:currentColor;stroke-width:1.2}
.nrail .rpn{fill:var(--accent,#0f62fe);opacity:.85;transform-box:fill-box;transform-origin:left center;transition:transform .25s cubic-bezier(.2,0,.38,.9),fill .25s}
.nrail:hover .rpn{opacity:1}
@media (min-width:1056px){body.rail .nrail .rpn,body.open .nrail .rpn,body.ropen .nrail .rpn{transform:scaleX(.3)}}
@media (max-width:1055px){.nrail{display:none}}
@media (min-width:1056px){
  #sidenav{transition:width .2s cubic-bezier(.2,0,.38,.9)}
  body.rail #sidenav,body.open #sidenav,body.ropen #sidenav{width:64px;overflow-x:hidden}
  body.rail .nhome,body.open .nhome,body.ropen .nhome{flex-direction:column}
  body.rail .nhome .ni,body.open .nhome .ni,body.ropen .nhome .ni{width:calc(100% - 8px);flex:none}
  body.rail .nrail,body.open .nrail,body.ropen .nrail{left:52px}
  body.rail #sidenav .nl,body.open #sidenav .nl,body.ropen #sidenav .nl{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
  body.rail #sidenav .tag,body.open #sidenav .tag,body.ropen #sidenav .tag,body.rail .nfoot,body.open .nfoot,body.ropen .nfoot{display:none}
}

/* Hugging Face access, opened from the account menu: a compact dialog */
dialog#dlbox.hfonly{width:min(600px,96vw)!important;height:fit-content!important;min-height:0!important;max-height:92vh}
.hfpage{display:flex;flex-direction:column;gap:18px}
.hfstat{display:flex;align-items:center;gap:12px;padding:14px 16px;background:var(--l2,var(--surface-2));border-left:3px solid var(--bds,#8d8d8d)}
.hfstat.on{border-left-color:var(--ok)}
.hfstat .hfdot{width:10px;height:10px;border-radius:50%;background:var(--tx3,#8d8d8d);flex:none}.hfstat.on .hfdot{background:var(--ok)}
.hfstat>div{flex:1;min-width:0}.hfstat b{display:block;font-weight:600;font-size:16px}.hfstat span:not(.hfdot){display:block;color:var(--tx2);font-size:14px;margin-top:2px}
.hflab{display:block;font-size:14px;color:var(--tx2);margin:0 0 6px}
.hfrow{display:flex;gap:8px}.hfrow input{flex:1;min-width:0}
.hfpage .hflab{margin-bottom:-12px}
.hferr{color:var(--bad);margin-top:-10px}.hfwarn{color:var(--warn)}
.hfgrid{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--bd)}
.hfgrid>div{padding:14px 16px}.hfgrid>div+div{border-left:1px solid var(--bd)}
.hfpage h4{margin:0 0 8px;font-size:14px;font-weight:600}
.hfgrid ul{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.hfgrid li{display:flex;gap:8px;align-items:flex-start;font-size:14px;line-height:20px}
.hfgrid .ic.hfok{width:16px;height:16px;flex:none;margin-top:2px;color:var(--ok)}.hfno{width:16px;flex:none;text-align:center;color:var(--tx3,#8d8d8d)}
.hfhow ol{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:4px;font-size:14px}
.hfhow a{color:var(--link);display:inline-flex;align-items:center;gap:4px}.hfhow a .ic{width:14px;height:14px}
.hffoot{margin:0;padding-top:12px;border-top:1px solid var(--bd);color:var(--tx2);font-size:13px}

/* the same list pieces on every page */
table:not(.dt) th.sortable{cursor:pointer;user-select:none;white-space:nowrap}
table:not(.dt) th .sa{width:16px;height:16px;vertical-align:-3px;opacity:0;margin-left:8px;transition:opacity .15s,transform .2s}
table:not(.dt) th.num .sa{margin-left:0;margin-right:8px}
table:not(.dt) th.sortable:hover .sa,table:not(.dt) th[aria-sort] .sa{opacity:1}
table:not(.dt) th[aria-sort=descending] .sa{transform:rotate(180deg)}
.mtab td.dact{text-align:right;white-space:nowrap;width:1%}
.mtab td.dact .runact{display:inline-flex;align-items:center;gap:2px;justify-content:flex-end}
.mtab td.jidc,.mtab th.c-jid{white-space:nowrap;text-align:left}
.srow .sub.nametaken{color:var(--warn)}
.srow .sub.nametaken[hidden]{display:none}
/* Drag the edge of the side menu or of a side panel to make it wider or narrower; double-click the edge for the usual width. */
#sidenav::after,#panel::before,#rpanel::before{content:"";position:absolute;top:0;bottom:0;width:6px;cursor:col-resize;z-index:6;transition:background .15s}
#sidenav::after{right:0}#panel::before,#rpanel::before{left:0}
#sidenav:hover::after,#panel:hover::before,#rpanel:hover::before{background:linear-gradient(90deg,transparent 2px,var(--bd) 2px,var(--bd) 4px,transparent 4px)}
body.rail #sidenav::after,body.open #sidenav::after,body.ropen #sidenav::after{display:none}
body.edgedrag,body.edgedrag *{cursor:col-resize!important;user-select:none!important}
body.edgedrag #sidenav,body.edgedrag #panel,body.edgedrag #rpanel,body.edgedrag .content,body.edgedrag .nrail{transition:none!important}
body.edgedrag #sidenav::after,body.edgedrag #panel::before,body.edgedrag #rpanel::before{background:var(--ac)}
/* A right-aligned number column next to a left-aligned one: keep them apart (Elapsed | Job ID, GPU energy | Benchmarks) */
th.num+th:not(.num):not(.r):not(.c-jid),td.num+td:not(.num):not(.r):not(.jidc){padding-left:48px!important}
table:not(.dt) th.num+th.c-jid,table:not(.dt) td.num+td.jidc{padding-left:48px!important}
/* Smaller screens: the layout follows the width the page actually has (its container), not the screen, and tightens a little */
@container content (max-width:1260px){
  .inner{padding:20px 20px 48px!important}
  .kpi,.cnodes{padding:16px 18px!important}
  .kpi b{font-size:26px!important;line-height:34px!important}
  .kpi .sub{font-size:13.5px!important}
  .hgrid.h3{grid-template-columns:minmax(0,1fr) minmax(0,1fr)!important}
  .hgrid.h3>:last-child{grid-column:1/-1}
}
.srow .flab{font-size:13px;color:var(--tx2);margin:8px 0 4px}.srow .flab:first-of-type{margin-top:0}
.lbl.req:not(.tipped)::after,.flab.req::after,.reqs{content:" *";color:var(--bad);font-weight:600}.reqs{margin-left:2px}
.steps{display:flex;align-items:center;list-style:none;margin:0;padding:12px 22px;gap:0;border-bottom:1px solid var(--border);background:var(--surface-2)}.steps li{display:flex;align-items:center;flex:1 1 0;min-width:0}.steps li:last-child{flex:0 1 auto}.steps li:not(:last-child):after{content:"";flex:1;height:2px;min-width:24px;margin:0 16px;background:var(--border);transition:background .3s}.steps li.done:not(:last-child):after{background:var(--accent)}.steps button{display:flex;align-items:center;gap:10px;background:none;border:0;padding:4px 6px;margin:-4px -6px;font:inherit;color:var(--tx2);cursor:pointer;text-align:left;white-space:nowrap}.steps button:hover .sl{color:var(--text)}.steps button:hover .sn{border-color:var(--accent)}.steps button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}.steps .sn{flex:none;display:grid;place-items:center;width:26px;height:26px;border-radius:50%;border:1.5px solid var(--tx3);font-size:13px;font-weight:600;color:var(--tx2);background:var(--surface);transition:all .25s}.steps .on .sn{background:var(--accent);border-color:var(--accent);color:#fff;box-shadow:0 0 0 4px color-mix(in srgb,var(--accent) 18%,transparent)}.steps .done .sn{border-color:var(--accent);color:var(--accent)}.steps .done .sn svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:2.2}.steps .sl{display:block;font-size:14px;line-height:18px;transition:color .2s}.steps .on .sl{color:var(--text);font-weight:600}.steps .done .sl{color:var(--text)}.steps small{display:block;font-size:12px;line-height:16px;color:var(--tx3);max-width:220px;overflow:hidden;text-overflow:ellipsis}
.btn.okdone{background:#198038!important;border-color:#198038!important;transition:background .2s}.btn.okdone .tcheck{width:22px;height:22px;fill:none!important;stroke:#fff!important;stroke-width:2;margin:0;vertical-align:-6px}.btn.okdone .tcheck *{fill:none!important}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
 <symbol id="i-menu" viewBox="0 0 16 16"><path d="M2 4h12M2 8h12M2 12h12"/></symbol>
 <symbol id="i-search" viewBox="0 0 16 16"><circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14"/></symbol>
 <symbol id="i-bell" viewBox="0 0 16 16"><path d="M4 11V7a4 4 0 018 0v4l1.5 1.5h-11zM6.5 14h3"/></symbol>
 <symbol id="i-help" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6"/><path d="M6.3 6.2A1.8 1.8 0 1 1 8 8.5V9.5M8 11.5v.5"/></symbol>
 <symbol id="i-moon" viewBox="0 0 16 16"><path d="M13 9.5A5.5 5.5 0 016.5 3a5.5 5.5 0 106.5 6.5z"/></symbol>
 <symbol id="i-sun" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1 1M11.6 11.6l1 1M3.4 12.6l1-1M11.6 4.4l1-1"/></symbol>
 <symbol id="i-home" viewBox="0 0 16 16"><path d="M2 7.5L8 2.5l6 5M3.5 6.5V13.5h9V6.5"/></symbol>
 <symbol id="i-jobs" viewBox="0 0 16 16"><path d="M2 3.5h12M2 8h12M2 12.5h12"/><path d="M5 2v3M9 6.5v3M7 11v3"/></symbol>
 <symbol id="i-data" viewBox="0 0 16 16"><ellipse cx="8" cy="4" rx="5" ry="2"/><path d="M3 4v8c0 1.1 2.2 2 5 2s5-.9 5-2V4M3 8c0 1.1 2.2 2 5 2s5-.9 5-2"/></symbol>
 <symbol id="i-train" viewBox="0 0 16 16"><path d="M2 13.5h12M3 11l3-4 3 2 4-5.5"/><path d="M10 3.5h3v3"/></symbol>
 <symbol id="i-eval" viewBox="0 0 16 16"><path d="M3 13.5V8M6.5 13.5V4M10 13.5V9.5M13.5 13.5V6"/></symbol>
 <symbol id="i-deploy" viewBox="0 0 16 16"><rect x="2" y="2.5" width="12" height="4.5"/><rect x="2" y="9" width="12" height="4.5"/><path d="M4.5 4.75h1M4.5 11.25h1"/></symbol>
 <symbol id="i-key" viewBox="0 0 16 16"><circle cx="5" cy="11" r="3"/><path d="M7.2 8.8L13.5 2.5M10.5 5.5l2 2M12.2 3.8l1.6 1.6"/></symbol>
 <symbol id="i-agent" viewBox="0 0 16 16"><rect x="3" y="5" width="10" height="8"/><path d="M8 2.5V5M6 9h.01M10 9h.01M1.5 8.5v2M14.5 8.5v2"/></symbol>
 <symbol id="i-reg" viewBox="0 0 16 16"><path d="M8 1.5l5.5 3v7L8 14.5l-5.5-3v-7zM2.5 4.5L8 7.5l5.5-3M8 7.5v7"/></symbol>
 <symbol id="i-mon" viewBox="0 0 16 16"><path d="M1.5 8.5h3l2-4 3 8 2-4h3"/></symbol>
 <symbol id="i-chart" viewBox="0 0 16 16"><path d="M2 2v12h12M4.5 10.5l3-3.5 2.5 2 3.5-4.5"/></symbol>
 <symbol id="i-chev" viewBox="0 0 16 16"><path d="M4 6l4 4 4-4"/></symbol>
 <symbol id="i-chevl" viewBox="0 0 16 16"><path d="M10 4L6 8l4 4"/></symbol>
 <symbol id="i-chevr" viewBox="0 0 16 16"><path d="M6 4l4 4-4 4"/></symbol>
 <symbol id="i-arrow" viewBox="0 0 16 16"><path d="M2.5 8h11M9 3.5L13.5 8 9 12.5"/></symbol>
 <symbol id="i-close" viewBox="0 0 16 16"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/></symbol><symbol id="i-eye" viewBox="0 0 16 16"><path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/></symbol><symbol id="i-pen" viewBox="0 0 16 16"><path d="M10.5 2.5l3 3-8 8H2.5v-3z M9 4l3 3"/></symbol><symbol id="i-side" viewBox="0 0 16 16"><rect x="2" y="2.5" width="12" height="11"/><path d="M6 2.5v11M3.6 5h1M3.6 7h1M3.6 9h1"/></symbol><symbol id="i-flow" viewBox="0 0 16 16"><rect x="1.5" y="6" width="3.5" height="4"/><rect x="11" y="2.5" width="3.5" height="4"/><rect x="11" y="9.5" width="3.5" height="4"/><path d="M5 8h3M8 4.5v7M8 4.5h3M8 11.5h3"/></symbol><symbol id="i-trash" viewBox="0 0 16 16"><path d="M2.5 4h11M6 4V2.5h4V4M3.8 4l.8 9.5h6.8l.8-9.5M6.6 6.5v4.8M9.4 6.5v4.8"/></symbol>
 <symbol id="i-over" viewBox="0 0 16 16"><circle cx="8" cy="3.5" r="1"/><circle cx="8" cy="8" r="1"/><circle cx="8" cy="12.5" r="1"/></symbol>
 <symbol id="i-sort" viewBox="0 0 16 16"><path d="M8 13V3M4 7l4-4 4 4"/></symbol>
 <symbol id="i-filter" viewBox="0 0 16 16"><path d="M2 3h12L9.5 8.5V13l-3 1.5v-6z"/></symbol>
 <symbol id="i-err" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.5" fill="currentColor" stroke="none"/><path d="M5.8 5.8l4.4 4.4M10.2 5.8l-4.4 4.4" stroke="#fff" stroke-width="1.5"/></symbol>
 <symbol id="i-down" viewBox="0 0 16 16"><path d="M8 2v9M4 7.5L8 11.5l4-4M2.5 14h11"/></symbol>
 <symbol id="i-up" viewBox="0 0 16 16"><path d="M8 11.5v-9M4 6l4-4 4 4M2.5 14h11"/></symbol>
 <symbol id="i-stop" viewBox="0 0 16 16"><rect x="3.5" y="3.5" width="9" height="9"/></symbol>
 <symbol id="i-ext" viewBox="0 0 16 16"><path d="M9 2.5h4.5V7M13.5 2.5L7.5 8.5M11.5 9.5v4h-9v-9h4"/></symbol>
 <symbol id="i-redo" viewBox="0 0 16 16"><path d="M13 3v4H9"/><path d="M12.6 7A5 5 0 103 9"/></symbol>
 <symbol id="i-chat" viewBox="0 0 16 16"><path d="M2.5 3h11v8H7l-3 2.5V11H2.5z"/></symbol>
 <symbol id="i-check" viewBox="0 0 16 16"><path d="M3 8.5l3.2 3.2L13 4.8"/></symbol>
 <symbol id="i-copy" viewBox="0 0 16 16"><rect x="5" y="5" width="8.5" height="8.5"/><path d="M11 5V2.5H2.5V11H5"/></symbol>
 <symbol id="i-clean" viewBox="0 0 16 16"><path d="M10 2l-5 7M3 9h6l-1.5 5H2zM11 11h3M12 13.5h2"/></symbol>
 <symbol id="i-distill" viewBox="0 0 16 16"><path d="M3 2.5h10L9.5 8v5.5l-3 1V8z"/></symbol>
</svg>

<header class="shell">
  <button class="hbtn" id="navbtn" type="button" aria-label="Open the menu" aria-expanded="false"><svg class="ic"><use href="#i-menu"/></svg></button>
  <a class="prod" href="#/" id="brand" aria-label="ExaAI, home"><svg class="xlogo" aria-hidden="true" focusable="false" viewBox="40 190 1463 375"><defs><linearGradient id="xlg1" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#0050FF"/><stop offset="1" stop-color="#00C8FF"/></linearGradient>
<linearGradient id="xlg2" x1="0" y1="1" x2="0.4" y2="0"><stop offset="0" stop-color="#0046F0"/><stop offset="1" stop-color="#1AA3FF"/></linearGradient>
<linearGradient id="xlg3" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#00C8FF"/><stop offset="1" stop-color="#0A6CFF"/></linearGradient></defs><polygon fill="url(#xlg1)" points="135,347 242,268 370,204 298,308"/><polygon fill="url(#xlg2)" points="298,308 370,204 370,438 298,501"/><polygon fill="url(#xlg1)" points="60,443 167,374 269,337 216,404"/><polygon fill="url(#xlg2)" points="216,404 269,337 269,482 216,531"/><polygon fill="url(#xlg1)" points="52,513 106,460 186,433 140,490"/><polygon fill="url(#xlg2)" points="140,490 186,433 186,508 140,551"/><path fill="#EA580C" d="M505.450770261219 258.0H657.1600803750837V300.49028801071665H561.6664434025452V341.08238446081714H651.4655056932351V383.57267247153385H561.6664434025452V433.50971198928335H660.372404554588V476.0H505.450770261219Z M748.7113194909577 392.3335565974548 689.7213663764232 312.463496316142H745.0609511051574L778.498325519089 360.9403884795713L812.3737441393168 312.463496316142H867.7133288680509L808.7233757535164 392.0415271265908L870.6336235766912 476.0H815.2940388479572L778.498325519089 424.3107836570663L742.1406563965171 476.0H686.8010716677829Z M973.5740120562625 402.40857334226394Q957.2203616878767 402.40857334226394 948.9705291359678 407.95713328868055Q940.7206965840589 413.5056932350971 940.7206965840589 424.3107836570663Q940.7206965840589 434.2397856664434 947.3643670462156 439.86135298057604Q954.0080375083724 445.48292029470866 965.8352310783656 445.48292029470866Q980.5827193569993 445.48292029470866 990.6577361018084 434.89685197588744Q1000.7327528466175 424.3107836570663 1000.7327528466175 408.39517749497656V402.40857334226394ZM1053.4440723375753 382.69658405894177V476.0H1000.7327528466175V451.76155391828536Q990.2196918955124 466.655056932351 977.0783657066308 473.44474212993975Q963.9370395177494 480.23442732752846 945.1011386470194 480.23442732752846Q919.6945746818486 480.23442732752846 903.8519758874749 465.41393168117884Q888.0093770931011 450.5934360348292 888.0093770931011 426.9390488948426Q888.0093770931011 398.17414601473547 907.7943737441392 384.74079035498994Q927.5793703951774 371.30743469524447 969.9236436704621 371.30743469524447H1000.7327528466175V367.21902210314806Q1000.7327528466175 354.8077695914267 990.9497655726724 349.04018754186205Q981.1667782987273 343.27260549229743 960.4326858673811 343.27260549229743Q943.6409912926993 343.27260549229743 929.1855324849296 346.63094440723376Q914.73007367716 349.98928332217014 902.3188211654386 356.70596115204285V316.8439383791025Q919.1105157401205 312.75552578700604 936.0482250502344 310.6383121232418Q952.9859343603482 308.52109845947757 969.9236436704621 308.52109845947757Q1014.166108506363 308.52109845947757 1033.8050904219692 325.9698593436035Q1053.4440723375753 343.41862022772943 1053.4440723375753 382.69658405894177Z"/><path fill="url(#xlg3)" d="M1250.6925653047556 436.28399196249165H1162.791694574682L1148.9202947086403 476.0H1092.4125920964502L1173.158740790355 258.0H1240.1795043536504L1320.9256530475552 476.0H1264.4179504353651ZM1176.8091091761553 395.8379102478232H1236.52913596785L1206.7421299397188 309.10515740120564Z M1349.8365706630946 258.0H1406.0522438044206V476.0H1349.8365706630946Z"/></svg></a>
  <label class="search"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Search everything</span><input id="gsearch" placeholder="Search jobs, runs, models and datasets" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="gres"><kbd>/</kbd></label>
  <div class="hr">
    <div class="gpuw"><button class="cstat" id="gpubtn" type="button" aria-haspopup="true" aria-expanded="false" aria-label="Free GPUs on the cluster"><span class="gmeter" aria-hidden="true"><i id="gmfill"></i></span><span id="cfree">GPUs: asking…</span></button><div class="gpupop" id="gpupop" role="dialog" aria-label="Free GPUs" hidden></div></div>
    <button class="hbtn" id="bellbtn" type="button" aria-label="Notifications" aria-haspopup="menu"><svg class="ic"><use href="#i-bell"/></svg><span class="badge-n" id="bell-n" hidden></span></button>
    <button class="hbtn" id="helpbtn" type="button" aria-label="Help and documentation" aria-haspopup="menu" aria-expanded="false"><svg class="ic"><use href="#i-help"/></svg></button>
    <button class="hbtn tsw" id="theme" type="button" role="switch" aria-checked="false" aria-label="Dark theme"></button>
    <button class="hbtn" id="who" type="button" aria-label="Account" aria-haspopup="menu" aria-expanded="false"><span class="avatar" id="avatar">·</span></button>
  </div>
</header>

<nav id="sidenav" aria-label="Sections">
  <div class="nhome"><button type="button" class="ni topi" data-go="overview" data-nav="overview"><svg class="ic"><use href="#i-home"/></svg><span class="nl">Home</span></button><button class="nrail" id="railbtn" type="button" aria-label="Show icons only in the menu" aria-pressed="false" title="Icons only"><svg class="rico" viewBox="0 0 16 16" aria-hidden="true"><rect class="rfr" x="1.5" y="2.5" width="13" height="11"/><rect class="rpn" x="2.5" y="3.5" width="4" height="9"/></svg></button></div>
  <button type="button" class="ni topi" data-go="home" data-nav="home"><svg class="ic"><use href="#i-jobs"/></svg><span class="nl">Jobs</span></button>
  <div class="nsep"></div>
  <button type="button" class="ni topi" data-go="datasets" data-nav="datasets"><svg class="ic"><use href="#i-data"/></svg><span class="nl">Datasets</span></button>
  <button type="button" class="ni topi" data-go="registry" data-nav="registry"><svg class="ic"><use href="#i-reg"/></svg><span class="nl">Models</span></button>
  <button type="button" class="ni topi" data-go="train" data-nav="train"><svg class="ic"><use href="#i-train"/></svg><span class="nl">Training</span></button>
  <button type="button" class="ni topi" data-go="evaluate" data-nav="evaluate"><svg class="ic"><use href="#i-eval"/></svg><span class="nl">Evaluation</span></button>
  <button type="button" class="ni topi" data-go="serve" data-nav="serve"><svg class="ic"><use href="#i-deploy"/></svg><span class="nl">Inference</span></button>
  <button type="button" class="ni topi" data-go="access" data-nav="access"><svg class="ic"><use href="#i-key"/></svg><span class="nl">API access</span></button>
  <div class="nsep"></div>
  <button type="button" class="ni topi" data-go="cluster" data-nav="cluster"><svg class="ic"><use href="#i-mon"/></svg><span class="nl">Cluster</span></button>
  <button type="button" class="ni topi" data-go="mlflow" data-nav="mlflow"><svg class="ic"><use href="#i-chart"/></svg><span class="nl">MLflow</span></button>
  <div class="nfoot"><div class="live" title="The page refreshes by itself"><span class="dot" id="dot"></span><span id="updated">connecting…</span></div><span id="nver">ExaAI</span><br>Built on Bhaskera<br>© 2026 C-DAC · <a id="nav-docs" href="#" target="_blank" rel="noopener">Documentation</a></div>
</nav>
<script>(function(){ var n=document.getElementById("sidenav"), g=document.createElement("span"); g.className="nglide"; g.setAttribute("aria-hidden","true"); n.insertBefore(g,n.firstChild);
  n.addEventListener("pointerover",function(e){ var b=e.target.closest(".ni:not([disabled])"); if(!b) return; var first=!n.classList.contains("glide");
    if(first) g.style.transition="none"; g.style.transform="translateY("+b.offsetTop+"px)"; g.style.height=b.offsetHeight+"px"; if(first){ void g.offsetWidth; g.style.transition=""; } n.classList.add("glide"); });
  n.addEventListener("pointerleave",function(){ n.classList.remove("glide"); });
})();</script>
<script>(function(){ var b=document.querySelector('#sidenav .ni[data-nav="'+XROUTE()+'"]'); if(b) b.classList.add("on"); })();</script>
<div class="scrim" id="scrim"></div>

<main>
  <div class="content" id="content"><div class="inner">
  <div class="view" data-view="home" id="jobs">
    <div class="crumb"><a href="#/home">ExaAI</a><span>/</span><span>Jobs</span></div>
    <div class="ph">
      <div><h1>Jobs</h1></div>
    </div>
    <div class="warnbar" id="diskwarn" hidden></div>
    <div class="xnote gone" id="fnote" role="status"><div><div class="box">
      <svg class="ic"><use href="#i-err"/></svg>
      <div class="t" id="fnote-t"></div>
      <button class="xbtn ghost sm" id="fnote-v" type="button">View job</button>
      <button class="ibtn" id="fnote-x" type="button" aria-label="Dismiss"><svg class="ic"><use href="#i-close"/></svg></button>
    </div></div></div>
    <section class="overview" aria-label="Summary">
      <div class="kpi"><span>Running</span><b id="k-run">–</b><div class="sub" id="k-run-s"></div></div>
      <div class="kpi"><span>Queued</span><b id="k-q">–</b><div class="sub" id="k-q-s"></div></div>
      <div class="kpi"><span>Failed, last 24 h</span><b id="k-f">–</b><div class="sub" id="k-f-s"></div></div>
      <div class="kpi"><span id="k-a-l">Allocation</span><b id="k-a">–</b><div class="meter" id="k-a-m" role="meter" aria-valuemin="0" aria-valuemax="100" hidden><i></i></div><div class="sub" id="k-a-s"></div></div>
      <div class="cnodes">
        <div class="hd"><span>Cluster now</span><b id="nhd">Updating…</b></div>
        <div class="ngrid" id="ngrid" role="img"></div>
        <div class="lg"><span><i style="background:var(--ac)"></i>Your jobs <b id="n-me">–</b></span><span title="Nodes running other users' jobs"><i style="background:var(--bds)"></i>Other <b id="n-ot">–</b></span><span><i style="box-shadow:inset 0 0 0 1px var(--bdi)"></i>Idle <b id="n-fr">–</b></span><span title="Held by a reservation for other users: you cannot start a job on them"><i style="box-shadow:inset 0 0 0 2px var(--bds)"></i>Reserved <b id="n-rs">–</b></span><span><i style="background:repeating-linear-gradient(135deg,var(--badc) 0 2px,transparent 2px 5px);box-shadow:inset 0 0 0 1px var(--badc)"></i>Down <b id="n-dn">–</b></span><span class="muted" id="n-per" style="margin-left:auto"></span></div>
      </div>
    </section>
    <section class="dt" aria-labelledby="dt-h">
      <div class="dth"><h2 id="dt-h">All jobs</h2><span>Data, training, evaluation and endpoints, running now and ended</span></div>
      <div class="tb">
        <label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter jobs</span><input id="jq" placeholder="Filter by name, kind, partition or job ID" autocomplete="off"></label>
        <div class="tabs" id="stabs" role="tablist"></div>
        <button class="ddb" id="b-kind" type="button" aria-haspopup="true" aria-expanded="false"><svg class="ic"><use href="#i-filter"/></svg><span id="kind-l">All kinds</span><svg class="ic chev"><use href="#i-chev"/></svg></button><button type="button" class="fclr" data-fclr="j" hidden>Clear filters</button>
        <div class="batch" id="batch"><span class="cnt" id="bcnt"></span><button type="button" id="b-bcancel">Cancel jobs</button><button type="button" id="b-bhide">Remove from list</button><button type="button" id="b-blogs"><svg class="ic"><use href="#i-down"/></svg>Download logs</button><span class="sep"></span><button type="button" id="b-bclear">Clear</button></div>
      </div>
      <div class="tw"><table>
        <thead><tr>
          <th class="cb"><input type="checkbox" id="cball" aria-label="Select all"></th>
          <th class="sortable c-status" data-k="state">Status<svg class="ic sa"><use href="#i-sort"/></svg></th>
          <th class="sortable c-name" data-k="name">Name<svg class="ic sa"><use href="#i-sort"/></svg></th>
          <th class="sortable c-kind" data-k="kind">Kind<svg class="ic sa"><use href="#i-sort"/></svg></th>
          <th class="c-prog">Progress</th>
          <th class="r sortable" data-k="secs"><svg class="ic sa"><use href="#i-sort"/></svg>Elapsed</th>
          <th class="sortable c-jid" data-k="id">Job ID<svg class="ic sa"><use href="#i-sort"/></svg></th>
        </tr></thead>
        <tbody id="rows"></tbody>
      </table></div>
      <div class="pg"><span id="pgz"></span><span class="grow" id="pgc"></span><span id="pgn"></span><button type="button" id="pgprev" disabled aria-label="Previous page"><svg class="ic"><use href="#i-chevl"/></svg></button><button type="button" id="pgnext" disabled aria-label="Next page"><svg class="ic"><use href="#i-chevr"/></svg></button></div>
    </section>
    <div id="flowv" class="flowv" aria-live="polite"></div>
    <aside id="panel" aria-label="Job details"></aside>
  </div>
  <div class="view" data-view="overview" hidden>
    <div class="phead phbtn"><div><h1 id="home-title">Home</h1><p id="home-meta"></p></div><label class="tgl"><input type="checkbox" id="home-charts" role="switch" checked><span class="tgl-t" aria-hidden="true"></span><span>Charts</span></label></div>
    <div class="hgrid h3">
      <section class="hcard"><div class="hch"><h2>At a glance</h2></div><div class="glance" id="sumrow"></div></section>
      <section class="hcard"><div class="hch"><h2>Recent runs</h2><button type="button" class="mi hlink" data-go="train" data-scroll="#runsec">All runs</button></div><div id="home-runs"></div><div id="pg-hr"></div></section>
      <section class="hcard"><div class="hch"><h2>Recently added</h2><span class="hlinks"><button type="button" class="mi hlink" data-go="datasets">Datasets</button><button type="button" class="mi hlink" data-go="registry">Models</button></span></div><div id="home-new"></div><div id="pg-ha"></div></section>
    </div>
    <div class="hgrid h2c" id="home-vis">
      <section class="hcard vcard"><div class="hch"><div><h2>Training activity</h2><span class="vsub">Runs started per day, last 30 days</span></div><span class="vnum" id="v-act-n"></span></div><div class="vbody" id="v-act"></div></section>
      <section class="hcard vcard"><div class="hch"><div><h2>Eval loss</h2><span class="vsub">Finished runs of one model, lower is better</span></div><span class="vhead"><select id="v-loss-m" class="vsel" aria-label="Model" hidden></select><span class="vnum" id="v-loss-n"></span></span></div><div class="vbody" id="v-loss"></div></section>
    </div>
  </div>
  <div class="view" data-view="train" hidden>
    <div class="phead phbtn"><div><h1>Training</h1><p>Training runs and their results.</p></div><div class="phact"><button class="btn" type="button" data-menu="train-more" aria-haspopup="menu">More<svg class="ic chev"><use href="#i-chev"/></svg></button><button class="xbtn" type="button" data-menu="train-new" aria-haspopup="menu">New training job<svg class="ic chev"><use href="#i-chev"/></svg></button></div></div>
  <section id="runsec">
    <h2>Runs <span class="count" id="runcount">0</span></h2>
    <div class="card ftb" id="runtools" hidden><div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="q" type="search" placeholder="Filter by name, job number or group" autocomplete="off"></label><div class="tabs" id="filter" role="tablist" aria-label="Filter by status">
      <button role="tab" data-f="" aria-pressed="true" class="on">All<span class="n"></span></button><button role="tab" data-f="RUNNING" aria-pressed="false">Running<span class="n"></span></button><button role="tab" data-f="FINISHED" aria-pressed="false">Completed<span class="n"></span></button><button role="tab" data-f="FAILED" aria-pressed="false">Failed<span class="n"></span></button><button role="tab" data-f="KILLED" aria-pressed="false">Cancelled<span class="n"></span></button>
    </div><button type="button" class="fclr" data-fclr="r" hidden>Clear filters</button></div></div>
    <div class="card tablebox">
      <div class="scroll"><table>
        <thead id="runhead"></thead>
        <tbody id="runs"></tbody>
      </table></div>
      <div id="pg-r"></div>
      <div class="runfoot" id="runfoot" hidden></div>
    </div>
  </section>
  </div>
  <div class="view" data-view="serve" hidden>
    <div class="phead phbtn"><div><h1>Inference</h1><p>Serve one or more models and compare their answers side by side.</p></div><div class="phact"><button class="xbtn" type="button" data-open="serve">Start inference</button></div></div>
  <div id="chat">
    <section class="dt" id="chat-info" aria-label="Chat" hidden></section>
    <section class="dt play" id="chat-live" aria-label="Chat" hidden>
      <aside class="pside">
        <h2>Endpoints</h2>
        <div id="chat-withlist"></div>
        <h2>Answers</h2>
        <div class="pset">
          <label for="chat-temp">Creativity<output id="chat-tempv">0.7</output></label>
          <input id="chat-temp" type="range" min="0" max="1.5" step="0.1" value="0.7" title="Higher gives more varied answers">
          <label for="chat-max">Longest answer</label>
          <select id="chat-max" aria-label="Longest answer in tokens"><option value="128">128 tokens</option><option value="256" selected>256 tokens</option><option value="512">512 tokens</option><option value="1024">1024 tokens</option></select>
        </div>
      </aside>
      <div class="pmain">
        <div class="chat-head">
          <div class="ptitle"><b id="chat-model"></b><span class="muted" id="chat-adapter"></span></div>
          <div class="chat-controls">
            <div class="seg" id="chat-mode" role="group" aria-label="Which model answers">
              <button data-m="tuned" aria-pressed="true">Tuned</button><button data-m="base" aria-pressed="false">Base</button><button data-m="both" aria-pressed="false" title="Ask the tuned and the base model the same question">Both</button>
            </div>
            <button class="btn small" id="chat-clear" type="button">Clear</button>
            <button class="btn small" id="chat-hide" type="button" title="The endpoint keeps running">Close chat</button>
            <button class="btn small" id="chat-close" type="button" title="Stops the endpoint and frees its GPU node">Stop endpoint</button>
          </div>
        </div>
        <dl class="pstats" id="chat-stats"></dl>
        <div class="msgs" id="chat-msgs" aria-live="polite"></div>
        <div class="attached" id="chat-files" hidden></div>
        <form class="composer" id="chat-form">
          <button class="btn" id="chat-attachbtn" type="button" hidden title="Attach an image, a video or an audio file">Attach</button>
          <input id="chat-file" type="file" multiple hidden>
          <textarea id="chat-input" rows="2" placeholder="Ask a question. Enter sends, Shift+Enter starts a new line." aria-label="Your message"></textarea>
          <button class="btn primary" id="chat-send" type="submit">Send</button><button class="btn" id="chat-stop" type="button" hidden>Stop</button>
        </form>
      </div>
    </section>
  </div>
  <section class="dt" id="depsec" aria-labelledby="dep-h" hidden>
    <div class="dth"><h2 id="dep-h">All endpoints</h2><span>Running now and recently ended</span></div>
    <div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="depq" type="search" placeholder="Filter by model or job ID" autocomplete="off"></label><div class="tabs" id="deptabs" role="tablist" aria-label="Filter by status"></div></div>
    <div class="tw"><table class="mtab">
      <colgroup><col style="width:15%"><col style="width:33%"><col style="width:19%"><col style="width:12%"><col><col style="width:96px"></colgroup>
      <thead><tr><th class="sortable" data-sk="dep:st">Status<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="sortable" data-sk="dep:name">Model<svg class="ic sa"><use href="#i-sort"/></svg></th><th>Where</th><th class="num sortable" data-sk="dep:secs"><svg class="ic sa"><use href="#i-sort"/></svg>Elapsed</th><th class="sortable c-jid" data-sk="dep:id">Job ID<svg class="ic sa"><use href="#i-sort"/></svg></th><th><span class="vh">Actions</span></th></tr></thead>
      <tbody id="deprows"></tbody>
    </table></div><div id="pg-dep"></div>
  </section>
  <section class="dt" id="readysec" aria-labelledby="ready-h" hidden>
    <div class="dth"><h2 id="ready-h">Ready to serve</h2><span>Models you can start an endpoint for</span></div>
    <div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="readyq" type="search" placeholder="Filter by name" autocomplete="off"></label><div class="tabs" id="readytabs" role="tablist" aria-label="Filter by kind"></div></div>
    <div class="tw"><table class="mtab">
      <colgroup><col style="width:32%"><col style="width:38%"><col style="width:18%"><col style="width:12%"></colgroup>
      <thead><tr><th class="sortable" data-sk="ready:name">Model<svg class="ic sa"><use href="#i-sort"/></svg></th><th>What it is</th><th class="sortable" data-sk="ready:t">Added<svg class="ic sa"><use href="#i-sort"/></svg></th><th><span class="vh">Actions</span></th></tr></thead>
      <tbody id="readyrows"></tbody>
    </table></div><div id="pg-ready"></div>
  </section>
  </div>
  <div class="view" data-view="access" hidden>
    <div class="phead phbtn"><div><h1>API access</h1><p>Let other people and programs use your models, each with their own key.</p></div><div class="phact"><button class="btn" type="button" id="ac-share">Share a model</button><button class="xbtn" type="button" id="ac-add">Add person</button></div></div>
    <section class="acbar" id="acbar" aria-label="Gateway" hidden><span class="acbi" id="ac-gwi"></span><div class="acbt" role="status"><b id="ac-gw"></b><span id="ac-gw-s"></span></div><button type="button" class="btn" id="ac-gwb" hidden></button></section>
    <section class="ackpi" aria-label="Summary">
      <div class="kpi"><span>Shared models</span><b id="ac-m">–</b><div class="sub" id="ac-m-s"></div></div>
      <div class="kpi"><span>Requests today</span><b id="ac-r">–</b><div class="sub" id="ac-r-s"></div></div>
      <div class="kpi"><span>Tokens today</span><b id="ac-t">–</b><div class="sub" id="ac-t-s"></div></div>
    </section>
    <section class="dt" aria-labelledby="ap-h">
      <div class="dth"><h2 id="ap-h">People</h2><span>Select a person to see their keys and limits</span></div>
      <div class="tb" id="aptb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="apq" type="search" placeholder="Filter by name, key or label" autocomplete="off"></label></div>
      <div class="tw"><table class="mtab" id="aptab">
        <colgroup><col style="width:22%"><col style="width:12%"><col style="width:14%"><col><col style="width:13%"><col style="width:14%"><col style="width:56px"></colgroup>
        <thead><tr><th class="sortable" data-sk="ap:name">Name<svg class="ic sa"><use href="#i-sort"/></svg></th><th>Access</th><th>Keys</th><th>Models</th><th class="num sortable" data-sk="ap:n"><svg class="ic sa"><use href="#i-sort"/></svg>Requests today</th><th class="num sortable" data-sk="ap:size"><svg class="ic sa"><use href="#i-sort"/></svg>Tokens today</th><th><span class="vh">Actions</span></th></tr></thead>
        <tbody id="aprows"></tbody>
      </table></div><div id="pg-ap"></div>
    </section>
    <section class="dt" aria-labelledby="as-h">
      <div class="dth"><h2 id="as-h">Shared models</h2><span>Chat servers that answer for each name</span></div>
      <div class="tw"><table class="mtab" id="astab">
        <colgroup><col style="width:22%"><col style="width:12%"><col><col style="width:14%"><col style="width:13%"><col style="width:16%"></colgroup>
        <thead><tr><th>Name</th><th>Status</th><th>Model</th><th class="num">Answering now</th><th>Ends</th><th class="c-jid">Job ID</th></tr></thead>
        <tbody id="asrows"></tbody>
      </table></div>
    </section>
    <div class="hgrid acgrid">
      <section class="hcard vcard"><div class="hch"><div><h2>Use</h2><span class="vsub">Tokens per day, last 30 days</span></div><span class="vnum" id="v-use-n"></span></div><div class="vbody" id="v-use"></div></section>
      <section class="hcard"><div class="hch"><h2>Connect</h2><div class="tabs" id="actabs" role="tablist" aria-label="How to connect"></div></div><div class="acconn" id="acconn"></div></section>
    </div>
    <section class="dt" id="acchg" aria-labelledby="ag-h" hidden>
      <div class="dth"><h2 id="ag-h">Recent changes</h2><span>Who changed access, and when</span></div>
      <div class="tw"><table class="mtab"><colgroup><col style="width:22%"><col style="width:16%"><col style="width:20%"><col></colgroup><thead><tr><th>When</th><th>By</th><th>Change</th><th>Details</th></tr></thead><tbody id="agrows"></tbody></table></div><div id="pg-ag"></div>
    </section>
  </div>
  <div class="view" data-view="evaluate" hidden>
    <div class="phead phbtn"><div><h1>Evaluation</h1><p>Benchmark scores of your models, side by side.</p></div><div class="phact"><button class="btn" type="button" data-menu="eval-more" aria-haspopup="menu">More<svg class="ic chev"><use href="#i-chev"/></svg></button><button class="xbtn" type="button" data-menu="eval-new" aria-haspopup="menu">New evaluation<svg class="ic chev"><use href="#i-chev"/></svg></button></div></div>
  <section class="dt" id="evjobsec" aria-labelledby="ej-h" hidden>
    <div class="dth"><h2 id="ej-h">Evaluation jobs</h2><span id="ej-sub"></span></div>
    <div class="tb" id="ejtb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="ejq" type="search" placeholder="Filter by name or job ID" autocomplete="off"></label><div class="tabs" id="ejtabs" role="tablist" aria-label="Filter by status"></div></div>
    <div class="tw"><table class="mtab">
      <colgroup><col style="width:15%"><col style="width:26%"><col style="width:14%"><col><col style="width:150px"></colgroup>
      <thead><tr><th class="sortable" data-sk="ej:st">Status<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="sortable" data-sk="ej:name">Evaluation<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="sortable" data-sk="ej:kind">Kind<svg class="ic sa"><use href="#i-sort"/></svg></th><th>Details</th><th class="sortable c-jid" data-sk="ej:id">Job ID<svg class="ic sa"><use href="#i-sort"/></svg></th></tr></thead>
      <tbody id="evjobs"></tbody>
    </table></div><div id="pg-ej"></div>
  </section>
  <section class="dt" id="evsec" aria-labelledby="ev-h" hidden>
    <div class="dth"><h2 id="ev-h">Scores</h2><span>Change from the base model, in percentage points</span></div>
    <div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="evq" type="search" placeholder="Filter by model or base model" autocomplete="off"></label><span class="evhint" id="evhint"></span></div>
    <div class="tw"><table class="mtab">
      <colgroup><col style="width:52px"><col><col style="width:8%"><col style="width:10%"><col style="width:21%"><col style="width:21%"><col style="width:10%"><col style="width:56px"></colgroup>
      <thead><tr><th class="cb"><span class="vh">Compare</span></th><th class="sortable" data-sk="ev:name">Model<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="num sortable" data-sk="ev:n"><svg class="ic sa"><use href="#i-sort"/></svg>Tests</th><th class="num sortable" data-sk="ev:avg"><svg class="ic sa"><use href="#i-sort"/></svg>Average</th><th>Best test</th><th>Weakest test</th><th class="sortable" data-sk="ev:started">Trained<svg class="ic sa"><use href="#i-sort"/></svg></th><th><span class="vh">Actions</span></th></tr></thead>
      <tbody id="evrows"></tbody>
    </table></div><div id="pg-ev"></div>
  </section>
  <section class="dt" id="cmpsec" aria-labelledby="cmp-h" hidden>
    <div class="dth"><h2 id="cmp-h">Comparison</h2><span>Percent correct on each test</span><span class="cmpkey" aria-hidden="true"><i class="k1"></i>Tuned<i class="k2"></i>Base</span></div>
    <div id="cmp"></div>
  </section>
  <section class="dt" id="cmpempty" aria-labelledby="ce-h"><div class="dth"><h2 id="ce-h">Scores</h2><span>Change from the base model, in percentage points</span></div><div class="xempty"><b>No scores yet</b>Use New evaluation to benchmark a model. Its scores appear here when the job finishes.</div></section>
  </div>
  <div class="view" data-view="registry" hidden>
    <div class="phead phbtn"><div><h1>Models</h1><p>Models you trained, downloaded or saved as full models.</p></div><div class="phact"><button class="btn" type="button" data-menu="model-more" aria-haspopup="menu">More<svg class="ic chev"><use href="#i-chev"/></svg></button><button class="xbtn" type="button" data-menu="model-add" aria-haspopup="menu">Add model<svg class="ic chev"><use href="#i-chev"/></svg></button></div></div>
  <section id="modsec">
    <span class="count" id="modcount" hidden>0</span>
    <div class="card ftb"><div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="mq" data-fq="m" placeholder="Filter by name, base model, run or folder" autocomplete="off"></label><div class="tabs" id="mtabs" role="tablist"></div><button class="ddb" id="b-msrc" data-fsrc="m" hidden type="button" aria-haspopup="true" aria-expanded="false"><svg class="ic"><use href="#i-filter"/></svg><span id="msrc-l">All sources</span><svg class="ic chev"><use href="#i-chev"/></svg></button><button type="button" class="fclr" data-fclr="m" hidden>Clear filters</button></div></div>
    <div id="msec-t">
    <div class="card tablebox"><div class="scroll"><table class="mtab">
      <colgroup><col style="width:22%"><col style="width:11%"><col style="width:22%"><col style="width:11%"><col style="width:9%"><col style="width:10%"><col style="width:8%"><col style="width:112px"></colgroup>
      <thead><tr><th class="sortable" data-sk="mt:name">Model<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="sortable" data-sk="mt:type">Type<svg class="ic sa"><use href="#i-sort"/></svg></th><th>From</th><th>Version</th><th class="num sortable" data-sk="mt:size"><svg class="ic sa"><use href="#i-sort"/></svg>Size</th><th class="sortable" data-sk="mt:t" style="padding-left:24px">Added<svg class="ic sa"><use href="#i-sort"/></svg></th><th class="num sortable" data-sk="mt:loss"><svg class="ic sa"><use href="#i-sort"/></svg>Eval loss</th><th><span class="vh">Actions</span></th></tr></thead>
      <tbody id="modeldl"></tbody>
      <tbody id="models"></tbody>
    </table></div><div id="pg-mt"></div></div>
    </div>
  </section>
  </div>
  <div class="view" data-view="datasets" hidden>
    <div class="phead phbtn"><div><h1>Datasets</h1><span id="data-prog" class="dprog"></span></div><div class="phact"><button class="btn" type="button" data-menu="data-process" aria-haspopup="menu" title="Prepare, clean and convert data">More<svg class="ic chev"><use href="#i-chev"/></svg></button><button class="xbtn" type="button" data-menu="data-add" aria-haspopup="menu">Add dataset<svg class="ic chev"><use href="#i-chev"/></svg></button></div></div>
  <section id="datasec">
    <span class="count" id="datacount" hidden>0</span>
    <div class="card ftb"><div class="tb"><label class="sbox"><svg class="ic"><use href="#i-search"/></svg><span class="vh">Filter</span><input id="dq" data-fq="d" placeholder="Filter by name, version, note or folder" autocomplete="off"></label><div class="tabs" id="dtabs" role="tablist"></div><button class="ddb" id="b-dsrc" data-fsrc="d" type="button" aria-haspopup="true" aria-expanded="false"><svg class="ic"><use href="#i-filter"/></svg><span id="dsrc-l">All sources</span><svg class="ic chev"><use href="#i-chev"/></svg></button><button type="button" class="fclr" data-fclr="d" hidden>Clear filters</button></div></div>
    <div class="card tablebox">
      <div class="scroll"><table>
        <thead><tr><th class="sortable" data-sk="d:name">Dataset<svg class="ic sa"><use href="#i-sort"/></svg></th><th>Version</th><th>Content</th><th>Source</th><th></th></tr></thead>
        <tbody id="datadl"></tbody>
        <tbody id="datarows"></tbody>
      </table></div>
      <div id="pg-d"></div>
    </div>
  </section>
  </div>
  <div class="view" data-view="cluster" hidden>
    <div class="phead phbtn"><div><h1>Cluster</h1><p>Where a job can start now, your job slots, and nodes that are out of service.</p></div><div class="phact"><button class="btn" type="button" data-open="tools" data-tool="recommend">Estimate resources</button></div></div>
  <div id="morebox"><div class="sumrow hstats" id="clstats"></div>
    <section class="hcard"><div class="hch"><h2>Where a job can start</h2><span class="muted" id="clnote"></span></div><div id="cluster"></div></section>
    <section class="hcard" style="margin-top:16px"><div class="hch"><h2>Faulty nodes</h2><span class="muted">New jobs skip them for 24 hours after the fault</span></div><div id="clbad"></div></section></div>
  </div>
  <div class="view" data-view="mlflow" hidden>
    <div class="phead"><h1>MLflow</h1><p>Open MLflow at the page you need.</p></div>
    <div class="agrid" id="ag-monitor"></div>
  </div>
  </div></div>
<aside id="rpanel" aria-label="Details"></aside>
<div id="gres" role="listbox" hidden></div>
</main>
<div class="pop" id="pop" role="menu"></div>

<dialog id="startbox">
  <div class="dlg-head"><button class="xbtn ghost" id="startback" style="margin-right:8px" type="button" hidden aria-label="Back"><svg class="ic" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>Back</button><b id="starttitle">Start a job</b><span class="spacer" style="flex:1"></span><button class="btn" id="startclose" type="button">Close</button></div>
  <ol class="steps" id="startsteps" aria-label="Training steps" hidden></ol>
  <div class="choices" id="startkind" role="tablist" aria-label="What to start">
    <button type="button" class="choice" data-k="recipe"><b>New training job</b><span>Describe a training run in a few choices, or write it yourself</span></button>
    <button type="button" class="choice" data-k="train"><b>Train from a saved recipe</b><span>Fine-tune with one of your recipes</span></button>
    <button type="button" class="choice" data-k="sweep"><b>Hyperparameter sweep</b><span>Try several values of a few options, one training job each, and compare the runs</span></button>
    <button type="button" class="choice" data-k="resume"><b>Resume from checkpoint</b><span>Continue a stopped run from its last checkpoint</span></button>
    <button type="button" class="choice" data-k="serve"><b>Start inference</b><span>Talk to the tuned model, the base model, or both</span></button>
    <button type="button" class="choice" data-k="eval"><b>Benchmark</b><span>Test one or more models, with the standard tests or your own</span></button>
    <button type="button" class="choice" data-k="register"><b>Register model</b><span>Keep a trained model under a name in the model registry</span></button>
    <button type="button" class="choice" data-k="tools"><b>Tools</b><span>Estimate resources, save as full model, clean data, or run an LLM judge</span></button>
  </div>
  <div class="startdesc" id="startdesc"></div>
  <div class="dlgbody">
    <div id="startnote" class="startnote" hidden></div>
    <div class="sfields" id="startfields"></div>
    <pre class="result" id="startout" hidden></pre>
    <aside id="nodepane" aria-label="Nodes on the cluster" hidden></aside>
  </div>
  <div class="dlg-foot"><div class="ssum" id="startsum"></div><button class="btn" id="startcheck" type="button" title="Runs the partition limits and the recipe check; submits nothing">Check first</button>
    <button class="btn primary" id="startgo" type="button">Start</button></div>
</dialog>
<dialog id="dlbox">
  <div class="dlg-head"><b id="dltitle">Download from Hugging Face</b><span class="spacer" style="flex:1"></span><button class="btn" id="dlclose" type="button">Close</button></div>
  <div class="dlgbody" id="dlbody" style="padding:16px 22px 18px"></div>
</dialog>
<dialog id="anabox">
  <div class="dlg-head"><b id="anatitle">Analysis</b><span class="spacer" style="flex:1"></span><button class="btn" id="anaclose" type="button">Close</button></div>
  <div class="dlgbody" id="anabody" style="padding:16px 22px 20px"></div>
</dialog>
<dialog id="acbox" class="small">
  <div class="dlg-head"><b id="actitle"></b><span class="spacer" style="flex:1"></span><button class="btn" id="acclose" type="button">Close</button></div>
  <div class="dlgbody" id="acbody" style="padding:16px 22px 18px"></div>
  <div class="dlg-foot"><button class="btn primary" id="acgo" type="button"></button></div>
</dialog>
<dialog id="databox" class="small">
  <div class="dlg-head"><b>Register dataset</b><span class="spacer" style="flex:1"></span><button class="btn" id="dataclose" type="button">Close</button></div>
  <div class="dlgbody" id="databody" style="padding:16px 22px 18px"></div>
  <div class="dlg-foot"><button class="btn primary" id="datago" type="button">Register</button></div>
</dialog>
<dialog id="bye" class="small">
  <div class="dlg-head"><b>Log out</b></div>
  <div class="dlgbody" style="padding:14px 22px 6px"><p id="bye-text" style="margin:0 0 10px;line-height:1.6"></p></div>
  <div class="dlg-foot"><button class="btn" id="bye-cancel" type="button">Stay</button><button class="btn primary" id="bye-ok" type="button">Log out</button></div>
</dialog>
<dialog id="guide" class="small">
  <div class="dlg-head"><b>Glossary</b><span class="spacer" style="flex:1"></span><button class="btn" id="guideclose" type="button">Close</button></div>
  <div class="dlgbody" style="padding:6px 22px 18px"><dl class="gloss">
    <dt>Run</dt><dd>One training session. Each one is a row under Runs.</dd>
    <dt>Recipe</dt><dd>The saved list of choices for one training run: which model, which examples, how long. Make one under Create recipe.</dd>
    <dt>Fine-tuning</dt><dd>Teaching a model that already exists more about your subject or your style, instead of building one from nothing.</dd>
    <dt>Tokenised data</dt><dd>Your examples turned into the numbers a model reads. It is done once, with Tokenization, and reused by every run.</dd>
    <dt>LoRA and adapter</dt><dd>LoRA trains a small add-on instead of the whole model. That add-on is the adapter: it is what a run produces, and what you chat with, test and register.</dd>
    <dt>QLoRA</dt><dd>LoRA with the original model squeezed to 4 bits, so it needs much less memory.</dd>
    <dt>Method (DDP, FSDP2, HSDP, Pipeline)</dt><dd>How the model is spread over the GPUs. QLoRA is the usual start. The Create recipe page says when each of the others fits.</dd>
    <dt>Step</dt><dd>One update of the model from one batch of examples. A run is a number of steps.</dd>
    <dt>Validation data and eval loss</dt><dd>Examples kept aside to check progress. Eval loss is the score on them: lower is better.</dd>
    <dt>Checkpoint</dt><dd>A snapshot saved during training. If a run stops, Resume continues from the last one.</dd>
    <dt>Node and GPU</dt><dd>A node is one machine; a GPU is one of the chips in it that does the work.</dd>
    <dt>Benchmark</dt><dd>A set of questions with known answers used to score a model, so you can compare it with its base model or with another one.</dd>
    <dt>Registry and alias</dt><dd>The registry is a named, numbered list of your trained models. An alias is a label you choose for one version, such as the one you use.</dd>
  </dl></div>
</dialog>
<div class="toast" id="toast" role="status" hidden></div>

<dialog id="logbox">
  <div class="dlg-head"><b id="logtitle">Log</b><span class="muted" id="logmeta"></span><span class="spacer" style="flex:1"></span>
    <label class="muted" style="display:flex;align-items:center;gap:6px"><input type="checkbox" id="follow" checked> follow</label>
    <button class="btn" id="copylog">Copy</button><button class="btn" id="closelog">Close</button></div>
  <div class="logpath" id="logpath" hidden><span class="muted">Stored on the cluster at</span> <code id="logfile"></code><button class="btn" id="copypath" title="Copy the path">Copy path</button></div>
  <pre id="logtext">loading…</pre>
</dialog>

<script>
(function(){
"use strict";
var $ = function(s){return document.querySelector(s)};
var esc = function(s){return String(s==null?"":s).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})};
var PROXY=false;
var PORT = location.port || "8265";
var MLFLOW = PROXY ? "mlflow/" : "http://mlflow.localhost:"+PORT+"/";
var GITHUB = "https://github.com/kishoryd/Bhaskera";
var svg = function(d){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'+d+'</svg>'};
var ICON = {
  ray:svg('<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>'),
  chart:svg('<path d="M3 3v18h18"/><path d="M7 15l4-5 3 3 5-7"/>'),
  log:svg('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M13 15h4"/>'),
  flask:svg('<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/>'),
  box:svg('<path d="M21 8l-9-5-9 5 9 5 9-5z"/><path d="M3 8v8l9 5 9-5V8M12 13v8"/>'),
  trace:svg('<path d="M3 6h10M7 12h14M5 18h8"/>'),
  book:svg('<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 21V5"/>'),
  code:svg('<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/>'),
  sun:svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/>'),
  moon:svg('<path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z"/>')
};
var GPN = null;
var state = null, filter = "", query = "", lastOk = 0, logJob = null, logTimer = null;

/* ---- theme ---- */
function isDark(){
  var t = document.documentElement.getAttribute("data-theme");
  return t ? t==="dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function paintTheme(){ var d=isDark(), b=$("#theme");
  if(!b.querySelector(".tsk")) b.innerHTML='<span class="tst" aria-hidden="true"><span class="tsk"></span></span>';
  b.querySelector(".tsk").innerHTML=d?ICON.moon:ICON.sun; b.setAttribute("aria-checked",d?"true":"false"); b.title=d?"Dark theme: switch to light":"Light theme: switch to dark"; }
try{ var saved = localStorage.getItem("bhaskera-theme"); if(saved) document.documentElement.setAttribute("data-theme", saved); }catch(e){}
var asked = (location.search.match(/[?&]theme=(light|dark)/)||[])[1];
if(asked) document.documentElement.setAttribute("data-theme", asked);
if(!document.documentElement.getAttribute("data-theme")) document.documentElement.setAttribute("data-theme", window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
$("#theme").addEventListener("click", function(){
  var next = isDark() ? "light" : "dark";
  function apply(){ document.documentElement.setAttribute("data-theme", next); try{ localStorage.setItem("bhaskera-theme", next); }catch(e){} paintTheme(); }
  /* The new theme wipes across the page in a circle that grows from this button. Browsers without view transitions, or set to
     reduce motion, switch at once. */
  if(!document.startViewTransition||(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)) return apply();
  var r=this.getBoundingClientRect(), x=r.left+r.width/2, y=r.top+r.height/2, end=Math.hypot(Math.max(x,innerWidth-x),Math.max(y,innerHeight-y));
  document.startViewTransition(apply).ready.then(function(){
    document.documentElement.animate({clipPath:["circle(0px at "+x+"px "+y+"px)","circle("+end+"px at "+x+"px "+y+"px)"]},
      {duration:500,easing:"cubic-bezier(.2,0,.38,.9)",pseudoElement:"::view-transition-new(root)"});
  }).catch(function(){});
});
paintTheme();

/* ---- formatting ---- */
function dur(s){
  if(s==null) return "–"; s=Math.max(0,Math.round(s));
  var d=Math.floor(s/86400), h=Math.floor(s%86400/3600), m=Math.floor(s%3600/60);
  if(d) return d+"d "+h+"h"; if(h) return h+"h "+(m<10?"0":"")+m+"m"; if(m) return m+" min"; return s+" s";
}
function ago(ts){
  if(!ts) return "–"; var s=Date.now()/1000-ts;
  if(s<60) return "just now"; if(s<3600) return Math.round(s/60)+" min ago";
  if(s<86400) return Math.round(s/3600)+" h ago"; return Math.round(s/86400)+" d ago";
}
function formatNumber(v,d){ return v==null||isNaN(v) ? "–" : Number(v).toFixed(d==null?2:d); }
function big(v){ if(v==null) return "–"; return v>=1e6 ? (v/1e6).toFixed(1)+"M" : v>=1e3 ? (v/1e3).toFixed(1)+"k" : String(Math.round(v)); }
function runBadge(r){                             /* the run's state the way the Jobs list shows a job's: a small icon and a plain word */
  if(r.status==="RUNNING" && r.stale) return '<span class="st" title="No new numbers for a while: the job has probably ended without closing the run">'+stIcon("cancelled")+'Stalled</span>';
  var m={RUNNING:["running","Running"],FINISHED:["completed","Completed"],FAILED:["failed","Failed"],KILLED:["cancelled","Cancelled"],SCHEDULED:["queued","Queued"]}[r.status]||["cancelled",r.status||"–"];
  return '<span class="st">'+stIcon(m[0])+esc(m[1])+'</span>';
}
function badge(st){
  var label={RUNNING:"Running",FINISHED:"Completed",COMPLETED:"Completed",PENDING:"Queued",COMPLETING:"Finishing",FAILED:"Failed",KILLED:"Cancelled",CANCELLED:"Cancelled",TIMEOUT:"Time limit",NODE_FAIL:"Node failure",OUT_OF_MEMORY:"Out of memory"}[st]||st;
  var icon={RUNNING:"running",FINISHED:"completed",COMPLETED:"completed",PENDING:"queued",COMPLETING:"running",SCHEDULED:"queued",FAILED:"failed",NODE_FAIL:"failed",OUT_OF_MEMORY:"failed",BOOT_FAIL:"failed"}[st]||"cancelled";
  return '<span class="st">'+stIcon(icon)+esc(label)+'</span>';                     /* the same small icon and plain word everywhere */
}
/* The row's three-dot menu, as on the Jobs list: shown on hover, click it to see what can be done. */
var openRowMenu=null;
function rowMenu(key,items){
  if(!items.length) return "";
  return '<details class="rowmenu" data-menu-id="'+esc(key)+'"'+(openRowMenu===key?" open":"")+'><summary class="ovb" aria-label="Actions" aria-haspopup="menu">'+ic("over","f")+'</summary><div class="rowmenu-list">'+items.join("")+'</div></details>';
}
function placeRowMenu(d){
  var sm=d.querySelector("summary").getBoundingClientRect(), l=d.querySelector(".rowmenu-list");
  l.style.visibility="hidden"; var h=l.offsetHeight, w=l.offsetWidth, top=sm.bottom+4;
  if(top+h>window.innerHeight-8) top=Math.max(8,sm.top-h-4);        // no room below: open upwards
  l.style.top=top+"px"; l.style.left=Math.max(8,sm.right-w)+"px"; l.style.visibility="";
}
document.addEventListener("toggle",function(e){
  var d=e.target; if(!d.classList||!d.classList.contains("rowmenu")) return;
  if(d.open){
    document.querySelectorAll(".rowmenu[open]").forEach(function(o){ if(o!==d) o.open=false; });
    openRowMenu=d.getAttribute("data-menu-id"); placeRowMenu(d);
  } else if(openRowMenu===d.getAttribute("data-menu-id")) openRowMenu=null;
},true);
// A table redraw (timers) recreates an open menu; put it back under its button.
new MutationObserver(function(){ document.querySelectorAll(".rowmenu[open]").forEach(placeRowMenu); }).observe(document.body,{childList:true,subtree:true});
function closeRowMenus(){ document.querySelectorAll(".rowmenu[open]").forEach(function(o){ o.open=false; }); }
document.addEventListener("click",function(e){
  var inside=e.target.closest&&e.target.closest(".rowmenu");
  if(!inside){ closeRowMenus(); return; }
  var b=e.target.closest("button"); if(b&&!b.hasAttribute("data-rm")&&b.getAttribute("data-dv")!=="remove"&&b.getAttribute("data-dv")!=="delete"&&b.getAttribute("data-md")!=="remove") setTimeout(closeRowMenus,0);    // "Remove" asks "Sure?" first, so its menu stays open
});
window.addEventListener("resize",closeRowMenus); window.addEventListener("scroll",closeRowMenus,true);
function link(href,label,icon,primary,why){
  if(PROXY&&/\.localhost:/.test(href||"")) return "";
  return '<a class="btn'+(primary?" primary":"")+'"'+(href?' href="'+esc(href)+'" target="_blank" rel="noopener"':' aria-disabled="true"'+(why?' title="'+esc(why)+'"':""))+'>'+ICON[icon]+esc(label)+'</a>';
}
function tile(k,v){ return '<div class="tile"><div class="k">'+esc(k)+'</div><div class="v">'+v+'</div></div>'; }
function stat(k,v,sub){ return '<div class="card stat"><div class="k">'+esc(k)+'</div><div class="v">'+esc(v==null?"–":v)+'</div><div class="s">'+esc(sub||"")+'</div></div>'; }
function safe(u){ return /^https?:\/\//.test(u||"") ? u : ""; }
function bench(r){
  var d=r.lm_eval||{}, keys=Object.keys(d);
  if(!keys.length) return '<span class="muted">–</span>';
  var title=keys.map(function(k){return k.replace(/_/g," ")+": "+(d[k]>=0?"+":"")+(100*d[k]).toFixed(1)+" points"}).join("\n");
  var avg=keys.reduce(function(a,k){return a+d[k]},0)/keys.length;
  return '<span title="'+esc(title)+'">'+keys.length+(keys.length===1?" test ":" tests ")+'<span class="'+(avg>0.005?"evup":avg<-0.005?"evdown":"muted")+'">'+(avg>=0?"+":"")+(100*avg).toFixed(1)+' pts</span></span>';
}
function runUrl(r){ return MLFLOW+"#/experiments/"+r.experiment_id+"/runs/"+r.run_id; }
/* MLflow, linked page by page so every part of it is one click away (MLflow 3 page addresses). */
function mlRun(r,tab){ return runUrl(r)+(tab?"/"+tab:""); }                 /* tab: model-metrics, system-metrics, artifacts */
function mlCompare(runs){
  var ids=[], ex=[];
  runs.forEach(function(r){ ids.push(r.run_id); if(ex.indexOf(r.experiment_id)<0) ex.push(r.experiment_id); });
  return MLFLOW+"#/compare-runs?runs="+encodeURIComponent(JSON.stringify(ids))+"&experiments="+encodeURIComponent(JSON.stringify(ex));
}
/* ---- jobs ---- */
var openNodes={};
function nodesHtml(nodes,id){
  if(!nodes || !nodes.length) return "";
  return '<details class="nodebox" data-job="'+esc(id)+'"'+(openNodes[id]?" open":"")+'><summary>GPU load per node ('+nodes.length+')</summary><div class="nodes">'+nodes.map(function(n){
    var gpus=(n.gpus||[]).map(function(g,i){
      var u=g.util==null?0:g.util;
      return '<div class="gpu"><span>GPU '+i+'</span><div class="bar'+(u>=97?" hot":"")+'"><i style="width:'+u+'%"></i></div><span>'+(g.util==null?"–":u+"%")+'</span></div>';
    }).join("");
    return '<div class="node"><div class="h"><b>'+esc(n.host)+'</b><span class="muted">'+(n.alive?"up":"down")+'</span></div>'+gpus+'</div>';
  }).join("")+'</div></details>';
}
function confirmText(label){ return "Confirm "+String(label).split(" ")[0].toLowerCase(); }   /* "Confirm cancel", "Confirm stop": short enough for the button */
var armed={id:null,until:0}, STOPPING={};   /* jobs asked to stop: Slurm can take a while to end them */
function jstopping(j){ var t=STOPPING[String(j.id)]; return j.state==="COMPLETING"||!!(t&&Date.now()-t<15*60000); }
function stoppingBtn(cls){ return '<button class="'+cls+'" type="button" disabled title="The cluster is ending this job; it leaves this list when it has stopped">Stopping …</button>'; }
function cancelBtn(j,label,cls){
  if(jstopping(j)) return stoppingBtn("btn "+(cls||""));
  var on=armed.id===String(j.id)&&Date.now()<armed.until;
  return '<button class="btn '+(cls||"")+(on?" confirm":"")+'" data-cancel="'+esc(j.id)+'" data-label="'+esc(label)+'" title="Stops this job on the cluster">'+(on?confirmText(label):label)+'</button>';
}
function jobLabel(j){ return String(j.name||"").replace(/^bhaskera-(train|serve|eval|judge|tokenize|tool)-/,"")||j.name; }   /* Slurm names are bhaskera-<task>-<name>; the card shows the task as a chip */
function serviceCard(j){
  var running=(j.state==="RUNNING"||j.state==="COMPLETING"), s=j.serve||{}, serve=j.kind==="serve";
  var h='<article class="card job" data-job-card="'+esc(j.id)+'"><div class="job-head">'+badge(j.state)+'<span class="job-name">'+esc(jobLabel(j))+'</span><span class="muted mono">#'+esc(j.id)+'</span>'+
        '<div class="meta"><span class="chip">'+(serve?"endpoint":"benchmark")+'</span><span class="chip">'+esc(j.partition)+'</span>'+
        (!running&&j.reason?'<span class="chip">'+esc(j.reason)+'</span>':"")+'</div></div>';
  h+=etaLine(j);
  if(!running) return h+'<div class="actions" style="margin-top:12px">'+cancelBtn(j,"Cancel job")+'</div></article>';
  var used=j.limit_s?Math.min(100,Math.round(100*j.elapsed_s/j.limit_s)):null;
  h+='<div class="progress"><div class="row"><span>'+(serve?(s.ready?'<b>Ready</b> · '+esc(s.model||"")+(s.adapter?' + adapter '+esc(s.adapter):''):'loading the model (a few minutes)'):'running the benchmarks')+'</span><span>'+dur(j.elapsed_s)+(j.limit_s?' of '+dur(j.limit_s):'')+'</span></div>'+
     (used!=null?'<div class="bar thin'+(used>=85?" hot":"")+'"><i style="width:'+used+'%"></i></div>':"")+'</div>'+(serve&&s.ready?serveMetrics(s):"")+'<div class="actions">'+
     (serve&&j.share?shareLink("btn primary"):serve&&s.ready?'<a class="btn primary" href="#/inference" data-chat="'+esc(j.id)+'">'+ICON.flask+'Open the chat</a>':"")+
     '<button class="btn" data-log="'+esc(j.id)+'" data-name="'+esc(jobLabel(j))+'">'+ICON.log+'Logs</button>'+
     cancelBtn(j,serve?"Stop endpoint":"Cancel job")+'</div></article>';
  return h;
}
function serveMetrics(s){                         /* live numbers from the server: requests, answer time, speed, model copies */
  var m=s.metrics; if(!m) return "";
  var sec=function(v){ return v==null?"–":(v<10?v.toFixed(1):Math.round(v))+" s"; };
  var tiles=[tile("Requests",esc(m.requests)+(m.in_flight?' <small>· '+esc(m.in_flight)+' in progress</small>':'')),
             tile("Time to first token",sec(m.avg_first_token_s)), tile("Average response time",sec(m.avg_latency_s)),
             tile("Throughput",m.tokens_per_s==null?"–":esc(m.tokens_per_s)+' <small>tokens/s</small>'),
             tile("Errors",'<span'+(m.errors?' style="color:var(--danger,#c0392b)"':'')+'>'+esc(m.errors)+'</span>')];
  var r=s.replicas_state;
  if(r&&Object.keys(r).length){
    var tot=0; Object.keys(r).forEach(function(k){ tot+=r[k]; });
    var bad=Object.keys(r).filter(function(k){ return k!=="RUNNING"; }).map(function(k){ return r[k]+" "+k.toLowerCase(); }).join(", ");
    tiles.push(tile("Replicas",esc((r.RUNNING||0)+" / "+tot)+' <small>running'+(bad?' · '+esc(bad):'')+'</small>'));
  } else if(s.replicas) tiles.push(tile("Replicas",esc(s.replicas)));
  return '<div class="tiles" title="Since the server started; refreshed every few seconds">'+tiles.join("")+'</div>';
}
function when(ts){                                /* clock time, with the day when it is not today */
  var d=new Date(ts), now=new Date(), t=d.toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"});
  if(d.toDateString()===now.toDateString()) return t;
  var tm=new Date(now.getTime()+86400000); if(d.toDateString()===tm.toDateString()) return "tomorrow "+t;
  return d.toLocaleDateString([], {day:"numeric",month:"short"})+" "+t;
}
function etaLine(j){                              /* one line under the job's name: when it should start or end */
  var t=j.train||{}, now=Date.now(), lim=j.limit_s, el=j.elapsed_s||0;
  if(j.state==="PENDING"){
    var st=j.start_est?Date.parse(j.start_est):NaN;
    return '<div class="eta">'+(isNaN(st)?'Start time not known yet':'Estimated start <b>'+when(st)+'</b> <span title="Slurm\'s own guess; it changes as other jobs end">(Slurm\'s estimate)</span>')+
           (lim?' · then runs for up to <b>'+dur(lim)+'</b> (time limit)':'')+'</div>';
  }
  if(j.state!=="RUNNING") return "";
  if(t.eta_s!=null){
    var end=now+t.eta_s*1000, over=lim&&(el+t.eta_s>lim);
    return '<div class="eta">Estimated finish <b>'+when(end)+'</b> · about '+dur(t.eta_s)+' left · total about '+dur(el+t.eta_s)+
           (over?' · <span style="color:var(--danger,#c0392b)">longer than the time limit: resume it after it stops</span>':'')+'</div>';
  }
  if(lim) return '<div class="eta">Ends by <b>'+when(now+(lim-el)*1000)+'</b> at the latest (time limit)'+(j.kind==="train"?'; a finish estimate appears once steps are logged':'')+'</div>';
  return "";
}
function num(v){ return v>=10000?Math.round(v/1000)+"k":v>=100?String(Math.round(v)):String(Math.round(v*10)/10); }
function creditTile(c){                           /* the allocation as a ring: used (filled) and free, from Slurm or the site's command */
  if(!c||c.error||c.used==null) return "";
  var title='Account '+c.account+(c.source==="slurm"?' (Slurm limit; refreshed every 5 min)':' (refreshed every 5 min)');
  if(!c.total) return '<div class="sumtile" title="'+esc(title)+'"><span class="k">'+esc(c.unit?c.unit.charAt(0).toUpperCase()+c.unit.slice(1):"Used")+' · '+esc(c.account)+'</span><span class="v">'+Math.round(+c.used||0).toLocaleString("en-US")+' <small>used</small></span><span class="s">No limit set</span></div>';
  var f=Math.min(1,c.used/c.total), R=22, C=2*Math.PI*R, hot=f>=0.9?"var(--danger,#c0392b)":f>=0.75?"#d08a1d":"var(--accent,#1F4E79)";
  var ring='<svg width="58" height="58" viewBox="0 0 58 58" role="img" aria-label="'+Math.round(100*f)+'% used"><circle cx="29" cy="29" r="'+R+'" fill="none" stroke="var(--border)" stroke-width="7"/>'+
    '<circle cx="29" cy="29" r="'+R+'" fill="none" stroke="'+hot+'" stroke-width="7" stroke-linecap="round" stroke-dasharray="'+(C*f).toFixed(1)+' '+C.toFixed(1)+'" transform="rotate(-90 29 29)"/>'+
    '<text x="29" y="30" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">'+Math.round(100*(1-f))+'%</text><text x="29" y="41" text-anchor="middle" font-size="8" fill="currentColor" opacity=".7">free</text></svg>';
  return '<div class="sumtile" title="'+esc(title)+'"><span class="k">Allocation · '+esc(c.account)+'</span><span class="v ring">'+ring+
    '<span><b>'+num(c.free)+'</b> <small style="display:inline">free</small><small>'+num(c.used)+' used of '+num(c.total)+' '+esc(c.unit)+'</small></span></span></div>';
}
function endedJobs(list){                         /* jobs that ended in the last day: how they ended and, for a failed one, why */
  if(!list||!list.length) return "";
  return '<section class="card ended"><h3>Ended in the last 24 hours</h3>'+list.map(function(j){
    var why=(j.reason||[]).map(function(r){ return '<li>'+esc(r)+'</li>'; }).join("");
    var end=j.end&&!isNaN(Date.parse(j.end))?' · ended '+when(Date.parse(j.end)):'';
    return '<div class="row">'+badge(j.state)+'<div class="what"><b>'+esc(jobLabel(j))+'</b> <span class="muted mono">#'+esc(j.id)+'</span>'+
      '<span class="muted"> · '+esc(j.kind)+(j.node_count?' · '+j.node_count+(j.node_count===1?' node':' nodes'):'')+end+'</span>'+
      (why?'<ul class="why">'+why+'</ul>':'')+'</div>'+
      (j.log?'<button class="btn small" data-log="'+esc(j.id)+'" data-name="'+esc(jobLabel(j))+'">'+ICON.log+'Logs</button>':'')+'</div>';
  }).join("")+'</section>';
}
function jobCard(j){
  if(j.kind==="serve"||j.kind==="eval") return serviceCard(j);
  var t=j.train||{}, running=(j.state==="RUNNING"||j.state==="COMPLETING");
  var base="http://job-"+j.id+".localhost:"+PORT+"/";
  var h='<article class="card job" data-job-card="'+esc(j.id)+'"><div class="job-head">'+badge(j.state)+'<span class="job-name">'+esc(jobLabel(j))+'</span>'+
        '<span class="muted mono">#'+esc(j.id)+'</span><div class="meta"><span class="chip">'+esc(j.partition)+'</span>'+
        '<span class="chip">'+j.node_count+(j.node_count===1?" node":" nodes")+(GPN?' · '+(GPN*j.node_count)+' GPUs':'')+'</span>'+
        (!running && j.reason ? '<span class="chip" title="Why the job waits">'+esc(j.reason)+'</span>' : "")+'</div></div>';
  h+=etaLine(j);
  if(running){
    var pr=t.progress, label;
    if(pr!=null){ label='<b>'+Math.round(pr*100)+'%</b> · step '+t.step+' of '+t.max_steps+(t.eta_s!=null?' · about '+dur(t.eta_s)+' left':''); }
    else if(t.step!=null){ label='step <b>'+t.step+'</b>'; }
    else if(j.kind==="other"){ label='not started from ExaAI, so it reports no training progress'; }   /* a job of yours from another tool */
    else { label='<span class="live-dot"></span>starting up – loading the model'; }
    var used=j.limit_s ? Math.min(100,Math.round(100*j.elapsed_s/j.limit_s)) : null;
    /* One bar per meaning, each with its own label: training progress (only once there is a step to count), then the time limit. */
    h+='<div class="progress"><div class="row"><span>'+label+'</span><span>'+(pr==null&&t.step==null&&j.kind!=="other"?dur(j.elapsed_s)+' so far':'')+'</span></div>'+
       (pr!=null ? '<div class="bar"><i style="width:'+Math.round(100*pr)+'%"></i></div>' : '')+
       (j.limit_s?'<div class="row tl"><span>Time limit</span><span>'+dur(j.elapsed_s)+' of '+dur(j.limit_s)+'</span></div>'+
         '<div class="bar thin'+(used>=85?' hot':'')+'" title="Time limit used: '+used+'%"><i style="width:'+used+'%"></i></div>':"")+'</div>';
    var tl=[];
    if(t.loss!=null) tl.push(tile("Loss",formatNumber(t.loss,3)));
    if(t.eval_loss!=null) tl.push(tile("Eval loss",formatNumber(t.eval_loss,3)));
    if(t.eval_acc!=null) tl.push(tile("Eval accuracy",formatNumber(100*t.eval_acc,1)+"<small> %</small>"));
    if(t.mfu!=null) tl.push(tile("MFU",formatNumber(t.mfu,1)+"<small> %</small>"));
    if(t.tok_s!=null) tl.push(tile("Tokens / s",big(t.tok_s)));
    if(t.step_s!=null) tl.push(tile("Step time",formatNumber(t.step_s,1)+"<small> s</small>"));
    var er=(state.runs||[]).filter(function(r){return String(r.job)===String(j.id)&&r.energy_kwh!=null})[0];
    if(er) tl.push(tile("GPU energy so far",formatEnergy(er.energy_kwh)));
    if(tl.length) h+='<div class="tiles">'+tl.join("")+'</div>';
    h+=nodesHtml(j.nodes,j.id);
  }
  if(j.kind==="other"){                           /* not started from ExaAI: show it, but leave it to the tool that started it */
    return h+'<div class="actions"><button class="btn" data-log="'+esc(j.id)+'" data-name="'+esc(jobLabel(j))+'">'+ICON.log+'Logs</button></div></article>';
  }
  if(!running){
    return h+'<div class="actions" style="margin-top:12px">'+cancelBtn(j,"Cancel job")+'</div></article>';
  }
  h+='<div class="actions">';
  if(running){
    h+=link(j.linked?base:null,"Ray Dashboard","ray",true,"Opens once the job's Ray head is up and the page has connected to it")+
       '<button class="btn" data-log="'+esc(j.id)+'" data-name="'+esc(jobLabel(j))+'">'+ICON.log+'Logs</button>';
  }
  h+=link(j.run?runUrl(j.run):(running?MLFLOW:null),j.run?"MLflow run":"MLflow","flask")+cancelBtn(j,"Cancel job","end")+'</div></article>';
  return h;
}
function emptyJobs(){
  return '<div class="quiet"><div><b style="color:var(--text)">Nothing is running</b><div>Start a training run, or chat with or benchmark a model you trained.</div></div></div>';
}

/* ---- runs ---- */
function formatEnergy(v){ if(v==null) return "–"; return v<0.1 ? formatNumber(v*1000,0)+'<small> Wh</small>' : formatNumber(v,v<10?2:1)+'<small> kWh</small>'; }
function renderRuns(){
  var rows=(state.runs||[]).filter(function(r){
    if(filter && r.status!==filter) return false;
    if(query && (r.name+" "+r.job+" "+(r.group||"")).toLowerCase().indexOf(query.toLowerCase())<0) return false;
    return true;
  });
  $("#runcount").textContent=rows.length;
  $("#runtools").hidden=(state.runs||[]).length<=6;
  Array.prototype.forEach.call($("#filter").querySelectorAll("button"),function(b){ var f=b.getAttribute("data-f"); b.querySelector(".n").textContent=(state.runs||[]).filter(function(r){ return !f||r.status===f; }).length; });
  var all=state.runs||[], hasEval=all.some(function(r){return r.eval_loss!=null}), hasBench=all.some(function(r){return r.lm_eval&&Object.keys(r.lm_eval).length}), hasEnergy=all.some(function(r){return r.energy_kwh!=null});
  $("#runhead").innerHTML='<tr>'+sth("r","status","Status")+sth("r","name","Run")+sth("r","started","Started")+sth("r","secs","Elapsed","num",'How long the run has been training, or trained for')+(hasEval?sth("r","loss","Eval loss","num"):'')+(hasEnergy?sth("r","kwh","GPU energy","num",'Energy the GPUs of the run used, worked out from the power they drew. CPUs, fans and the network are not counted.'):'')+(hasBench?'<th>Benchmarks</th>':'')+'<th><span class="vh">Actions</span></th></tr>';
  var shown=pageOf("r",rows);
  $("#runs").innerHTML = rows.length ? shown.map(function(r){
    var ic2=[];
    if(r.has_model&&r.status!=="RUNNING"){ ic2.push(riaBtn("chat","Chat with it",'data-start="serve" data-run="'+esc(r.run_id)+'"'),riaBtn("eval","Benchmark it",'data-start="eval" data-run="'+esc(r.run_id)+'"')); }
    if(r.status!=="RUNNING"||r.stale) ic2.push(riaBtn("trash","Remove from the list",'data-rm="'+esc(r.run_id)+'"',"rdel"));
    var act=rowActs(ic2,"r|"+r.run_id);
    return '<tr data-side="run|'+esc(r.run_id)+'"><td>'+runBadge(r)+'</td><td>'+(PROXY&&!(state.portal&&state.portal.mlflow)?'<span class="run">'+esc(r.name)+'</span>':'<a class="run" href="'+esc(runUrl(r))+'" target="_blank" rel="noopener">'+esc(r.name)+'</a>')+(r.group?' <span class="chip">'+esc(r.group)+'</span>':"")+(r.dataset?' <span class="chip" title="The data this run trained on'+(r.dataset.status==="changed"?" (the files differed from the registered version when it started)":"")+'">'+esc(r.dataset.name)+' v'+esc(r.dataset.version)+(r.dataset.status==="changed"?" ⚠":"")+'</span>':"")+'</td>'+
      '<td class="muted">'+ago(r.started)+'</td><td class="num">'+(r.duration_s!=null?dur(r.duration_s):'<span class="muted">–</span>')+'</td>'+(hasEval?'<td class="num">'+formatNumber(r.eval_loss,3)+'</td>':'')+(hasEnergy?'<td class="num">'+formatEnergy(r.energy_kwh)+'</td>':'')+(hasBench?'<td>'+bench(r)+'</td>':'')+'<td class="dact">'+act+'</td></tr>';
  }).join("") : '<tr><td colspan="9" class="muted" style="text-align:center;padding:26px">'+(all.length?"No runs match.":"No runs yet.")+'</td></tr>';
  runFoot(rows,all); sideMark(); if(RS&&RS.key.indexOf("run|")===0) sideRefresh();
}
var runShow=10;
function runFoot(rows,all){
  var f=$("#runfoot"), bad=all.filter(function(r){return r.status==="FAILED"||r.status==="KILLED"||r.stale}), h="";
  h+='<span class="spacer"></span>';
  if(bad.length) h+='<button class="btn small" data-clear="bad" data-ids="'+bad.map(function(r){return r.run_id}).join(",")+'" title="Take the failed, killed and stalled runs off the list (MLflow keeps them hidden)">Clear failed and stalled ('+bad.length+')</button>';
  f.innerHTML=h; f.hidden=!h.replace(/<span class="spacer"><\/span>/,"");
}
function removeRuns(ids,btn){
  if(btn) btn.disabled=true;
  postLaunch({kind:"runs",action:"remove",runs:ids}).then(function(r){
    if(!r.j||r.j.error){ toast((r.j&&r.j.error)||"Could not remove those runs."); if(btn) btn.disabled=false; return; }
    var gone={}; ids.forEach(function(i){ gone[i]=1; }); (r.j.skipped||[]).forEach(function(x){ delete gone[x.run_id]; });
    state.runs=(state.runs||[]).filter(function(x){ return !gone[x.run_id]; }); renderRuns();
    toast("Removed "+r.j.removed+(r.j.removed===1?" run":" runs")+" from the list."+((r.j.skipped||[]).length?" "+r.j.skipped.length+" could not be removed ("+r.j.skipped[0].reason+").":"")+" They are only hidden in MLflow.");
    refresh();
  }).catch(function(){ toast("The page could not reach the hub."); if(btn) btn.disabled=false; });
}
function runRmClick(e){
  var b=e.target.closest("button[data-rm]"); if(!b) return;
  if(b.getAttribute("data-sure")!=="1"){ b.setAttribute("data-sure","1"); b.textContent="Sure? Remove"; setTimeout(function(){ if(b.isConnected){ b.removeAttribute("data-sure"); b.textContent="Remove"; } },4000); return; }
  removeRuns([b.getAttribute("data-rm")],b);
}
$("#runs").addEventListener("click",runRmClick); $("#rpanel").addEventListener("click",runRmClick);
$("#runfoot").addEventListener("click",function(e){
  var b=e.target.closest("button"); if(!b) return;
  var m=b.getAttribute("data-rows");
  if(m){ runShow=m==="more"?runShow+10:m==="all"?100000:10; renderRuns(); return; }
  if(b.hasAttribute("data-clear")){
    if(b.getAttribute("data-sure")!=="1"){ b.setAttribute("data-sure","1"); var t=b.textContent; b.textContent="Sure? "+t; setTimeout(function(){ if(b.isConnected) renderRuns(); },4000); return; }
    removeRuns(b.getAttribute("data-ids").split(","),b);
  }
});


/* ---- data versions, downloads and Hugging Face access ---- */
function postLaunch(body){ return api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(body)}); }
function formatBytes(n){ if(n==null) return "–"; return n>=2**30?(n/2**30).toFixed(n>=10*2**30?0:1)+" GB":n>=2**20?(n/2**20).toFixed(0)+" MB":n>=1024?(n/1024).toFixed(0)+" KB":n+" B"; }
var TASK={state:"idle"}, TASKS=[], taskTimer=null;
function live(t){ return t.state==="running"||t.state==="hashing"; }
function taskLine(t){
  if(!t||t.state==="idle") return "";
  var pr=t.total?Math.min(100,Math.round(100*(t.done||0)/t.total)):null, running=live(t);
  var what=t.kind==="download"?'<b>'+esc(t.repo)+'</b> <span class="muted">'+esc(t.what||"")+'</span>':(t.kind==="hash"?'<b>'+esc(t.name||"dataset")+'</b> <span class="muted">fingerprint</span>':"");
  return '<div class="dlprog">'+(what?'<div class="row"><span>'+what+'</span>'+(running&&t.kind==="download"?'<button class="btn small" data-dl-cancel="'+esc(t.id)+'" type="button">Cancel</button>':"")+'</div>':"")+
    '<div class="row"><span>'+esc(t.message||t.state)+'</span><span>'+(running&&pr!=null?pr+"% · "+formatBytes(Math.min(t.done||0,t.total))+" of "+formatBytes(t.total):"")+'</span></div>'+
    (running?'<div class="bar"><i style="width:'+(pr==null?8:pr)+'%"></i></div>':"")+'</div>';
}
function showTask(){
  var t=TASK, box=$("#dl-prog");
  var dls=TASKS.filter(function(x){return x.kind==="download";}).slice().reverse();      // newest first
  var ended=dls.filter(function(x){return !live(x);}).length;
  if($("#models")) renderModels();
  if($("#datadl")) $("#datadl").innerHTML=dlRows("dataset");
  if(box) box.innerHTML=(ended?'<div style="display:flex;justify-content:flex-end"><button class="btn small" id="dl-clear" type="button">Clear finished</button></div>':"")+dls.slice(0,8).map(taskLine).join("");
  var hs=TASKS.filter(function(x){return x.kind==="hash";}); if(hs.length) t=hs[hs.length-1];       // the dataset line shows the newest fingerprint task
  $("#data-prog").textContent=(t.kind==="hash"&&t.state!=="idle")?(t.state==="hashing"?(t.message+(t.total?" · "+Math.min(100,Math.round(100*(t.done||0)/t.total))+"%":"")):t.message):"";
}
function pollTask(){
  postLaunch({kind:"download",action:"status"}).then(function(r){
    var before={}; TASKS.forEach(function(x){ before[x.id]=x.state; });
    var list=(r.j&&r.j.tasks)||[]; TASKS=list; TASK=list.length?list[list.length-1]:((r.j&&r.j.task)||{state:"idle"}); showTask();
    var changed=false;
    list.forEach(function(x){
      if((before[x.id]==="running"||before[x.id]==="hashing")&&!live(x)){
        changed=true; if(!(x.state==="done"&&x.kind==="hash")) toast(x.state==="done"?doneLine(x):(x.state==="cancelled"?"Cancelled.":"Did not finish: "+x.message));   /* a dataset fingerprinted: the table shows it, no message on top */
      }
    });
    if(changed) loadModels();
    if(list.some(live)){ clearTimeout(taskTimer); taskTimer=setTimeout(pollTask,2000); }
  }).catch(function(){ clearTimeout(taskTimer); taskTimer=setTimeout(pollTask,5000); });
}
function doneLine(x){                     /* short: the folder is on the Models or Datasets page */
  var r=x.result||{}, n=String(x.repo||x.name||"").split("/").pop();
  if(x.kind==="download") return "Downloaded "+(r.dataset||n);
  return String(x.message||"Done.").split(/ (?:to|in|at) \//)[0];
}
function watchTask(){ clearTimeout(taskTimer); taskTimer=setTimeout(pollTask,400); }

var downloadState={what:"model",repo:"",rev:"",label:"",target:"",preview:null,msg:"",confirm:false,hf:null,hfmsg:"",busy:false};
function hfAccessHtml(){
  var h=downloadState.hf;
  if(h===null) return '<div class="dlcard"><b>Hugging Face access</b><div class="muted">Checking …</div></div>';
  if(h.signed_in) return '<div class="dlcard"><b>Hugging Face access</b><div>Signed in'+(h.user?' as <b>'+esc(h.user)+'</b>':"")+(h.source==="environment"?' <span class="muted">(key from the environment)</span>':(h.last_login?' <span class="muted">· last sign-in '+esc(new Date(h.last_login*1000).toLocaleString())+'</span>':""))+'. <button class="btn small" id="hf-out" type="button" style="margin-left:8px">Sign out</button></div></div>';
  var tip='<span class="tip" tabindex="0" role="button" aria-label="What this means"><b aria-hidden="true">i</b><span class="tipbox" role="tooltip"><span class="tp">A key is only needed for private repositories and for models that ask you to accept a licence first (Llama, for example).</span><span class="tp">Create one with read access at huggingface.co/settings/tokens. It is kept in a private file in your own folders and never shown again.</span></span></span>';
  return '<div class="dlcard"><b>Hugging Face access</b>'+tip+(h.problem?'<div class="muted" style="color:var(--warn)">'+esc(h.problem)+'</div>':"")+
    '<div class="muted" style="margin:4px 0 8px">Not signed in.</div>'+
    '<div style="display:flex;gap:8px"><input id="hf-key" type="password" autocomplete="off" spellcheck="false" placeholder="hf_…" style="flex:1"><button class="btn" id="hf-in" type="button">Sign in</button></div>'+
    (downloadState.hfmsg?'<div style="color:var(--bad);margin-top:6px">'+esc(downloadState.hfmsg)+'</div>':"")+'</div>';
}
/* The account menu's Hugging Face access: the key, what it opens, and how to get one. */
function hfAccessPage(){
  var h=downloadState.hf, on=!!(h&&h.signed_in), ok=ic("check","hfok"), no='<span class="hfno" aria-hidden="true">–</span>';
  var head=h===null?'<div class="hfstat"><span class="hfdot"></span><div><b>Checking …</b></div></div>':
    on?'<div class="hfstat on"><span class="hfdot"></span><div><b>Signed in'+(h.user?' as '+esc(h.user):'')+'</b><span>'+(h.source==="environment"?'Key from the environment':'Key saved in your folders'+(h.last_login?' · signed in '+esc(new Date(h.last_login*1000).toLocaleDateString([], {day:"numeric",month:"short",year:"numeric"})):''))+'</span></div>'+
        (h.source==="environment"?'':'<button class="btn" id="hf-out" type="button">Sign out</button>')+'</div>':
      '<div class="hfstat"><span class="hfdot"></span><div><b>Not signed in</b><span>Public models and datasets download without a key</span></div></div>';
  var form=on||h===null?'':(h.problem?'<div class="hfwarn">'+esc(h.problem)+'</div>':'')+
    '<label class="hflab" for="hf-key">Access key</label><div class="hfrow"><input id="hf-key" type="password" autocomplete="off" spellcheck="false" placeholder="hf_…"><button class="btn primary" id="hf-in" type="button">Sign in</button></div>'+
    (downloadState.hfmsg?'<div class="hferr">'+esc(downloadState.hfmsg)+'</div>':'');
  var what='<div class="hfgrid"><div><h4>Without a key</h4><ul><li>'+ok+'Public models</li><li>'+ok+'Public datasets</li></ul></div>'+
    '<div><h4>With a key</h4><ul><li>'+(on?ok:no)+'Gated models, after you accept their licence (Llama, Gemma)</li><li>'+(on?ok:no)+'Private repositories of your account</li></ul></div></div>';
  var how=on?'':'<div class="hfhow"><h4>Get a key</h4><ol><li>Open <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener">huggingface.co/settings/tokens'+ic("ext")+'</a></li><li>Create a token with <b>Read</b> access</li><li>Paste it above and sign in</li></ol></div>';
  return '<div class="hfpage">'+head+form+what+how+'<p class="hffoot">The key is kept in a private file in your own folders and is never shown again.</p></div>';
}
function dlFolder(repo){
  var wd=(state&&state.workdir)||"", name=String(repo||"").trim().split("/").pop();
  if(!wd||!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)) return "";
  var lab=downloadState.what==="dataset"&&/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(downloadState.label||"")?"-"+downloadState.label:"";
  return wd.replace(/\/+$/,"")+(downloadState.what==="model"?"/models/":"/data/")+name+lab;
}
function renderDl(){
  var pv=downloadState.preview, running=false;      // several downloads may run at once: the buttons stay available
  $("#dlbox .dlg-head b").textContent=downloadState.accessOnly?"Hugging Face access":downloadState.what==="dataset"?"Download a dataset from Hugging Face":"Download a model from Hugging Face";
  $("#dlbox").classList.toggle("hfonly",!!downloadState.accessOnly);
  if(downloadState.accessOnly){ $("#dlbody").innerHTML=hfAccessPage(); return; }     /* opened from the user menu: only the key */
  var h=hfAccessHtml()+

   '<div class="dlrow"><label for="dl-repo">Repository</label><input id="dl-repo" type="text" value="'+esc(downloadState.repo)+'" placeholder="'+(downloadState.what==="model"?"Qwen/Qwen3-14B":"owner/dataset-name")+'" spellcheck="false" autocomplete="off"><div class="sub">The name as it appears on huggingface.co (owner/name).</div></div>'+
   (downloadState.what==="dataset"?'<div class="dlrow"><label for="dl-label">Version name (optional)</label><input id="dl-label" type="text" maxlength="40" value="'+esc(downloadState.label||"")+'" placeholder="for example march-2026" spellcheck="false" autocomplete="off"><div class="sub">Shown beside the version number, to tell copies of the same dataset apart. Each copy gets its own folder.</div></div>':'')+
   '<div class="dlrow"><label for="dl-target">Save in this folder</label><input id="dl-target" data-path="dir" type="text" value="'+esc(downloadState.target)+'" placeholder="'+(downloadState.what==="dataset"?"/scratch/<project>/<you>/data/my-dataset":"/scratch/<project>/<you>/models/Qwen3-14B")+'" spellcheck="false" autocomplete="off"><div class="sub">Full path of the folder to save into. The folder is created if needed, and an interrupted download resumes here.</div></div>'+
   '<div style="display:flex;gap:10px;align-items:center"><button class="btn" id="dl-prev" type="button"'+(downloadState.busy||running?" disabled":"")+'>Check size</button>'+
   '<button class="btn primary" id="dl-go" type="button"'+(!pv||downloadState.busy||running||(pv.large&&!downloadState.confirm)?" disabled":"")+'>Download</button></div>';
  if(downloadState.msg) h+='<div style="margin-top:12px;color:var(--bad)">'+esc(downloadState.msg)+'</div>';
  if(pv){
    h+='<div class="dlcard" style="margin-top:14px"><b>'+esc(pv.repo)+'</b> <span class="muted">('+esc(pv.revision)+(pv.sha?" · "+esc(pv.sha):"")+')</span><div>'+formatBytes(pv.bytes)+' in '+pv.files+' file'+(pv.files===1?"":"s")+(pv.license?' · licence '+esc(pv.license):"")+'</div>'+
      (pv.gated?(pv.access==="granted"?'<div class="muted">Gated: your key has access.</div>':
        '<div style="color:var(--warn);margin-top:4px">'+(pv.access==="sign-in"?'Gated: sign in above with your Hugging Face key, then check again.':!pv.access?'Gated: access could not be checked from here. Download anyway: it stops with a clear message if your key has no access.':
          'Gated: the key you signed in with'+(downloadState.hf&&downloadState.hf.user?' (Hugging Face account <b>'+esc(downloadState.hf.user)+'</b>)':'')+' has no access to this repository yet. Access is given per account: if you were approved on another account, sign in here with a key of that account. Otherwise accept the terms (or request access) on the repository page while signed in as that account, then check again.')+'</div>'+
        '<div class="chips" style="margin-top:6px">'+(pv.page?'<a class="btn small primary" href="'+esc(pv.page)+'" target="_blank" rel="noopener">Request access on huggingface.co</a>':'')+'<button class="btn small" id="dl-recheck" type="button">Check again</button></div>'):"")+
      (pv.private?'<div class="muted">A private repository.</div>':"")+
      '<div class="muted" style="margin-top:4px">Largest: '+pv.largest.slice(0,3).map(function(f){return esc(f.name)+" ("+formatBytes(f.bytes)+")"}).join(", ")+'</div>'+
      (pv.large?'<label style="display:flex;gap:8px;align-items:center;margin-top:8px"><input type="checkbox" id="dl-confirm"'+(downloadState.confirm?" checked":"")+'> This is a large download on this machine. Go ahead.</label>':"")+'</div>';
  }
  $("#dlbody").innerHTML=h; tipify($("#dlbody")); showTask();
}
function loadHfStatus(){ postLaunch({kind:"hf",action:"status"}).then(function(r){ downloadState.hf=r.j&&!r.j.error?r.j:{signed_in:false}; if($("#dlbox").open) renderDl(); }).catch(function(){ downloadState.hf={signed_in:false}; if($("#dlbox").open) renderDl(); }); }
function openDl(what){
  downloadState.accessOnly=what==="access";
  if(what==="model"||what==="dataset"){ if(downloadState.what!==what){ downloadState.what=what; downloadState.preview=null; downloadState.msg=""; } }
  downloadState.hf=null; downloadState.hfmsg=""; renderDl(); $("#dlbox").showModal(); loadHfStatus();
  if(what==="access"){ setTimeout(function(){ var k=$("#hf-key"); if(k) k.focus(); },300); }
  pollTask();
}
$("#dlclose").addEventListener("click",function(){ $("#dlbox").close(); });
$("#dlbody").addEventListener("input",function(e){
  var id=e.target.id; if(id==="dl-repo"){ downloadState.repo=e.target.value; downloadState.preview=null; downloadState.msg=""; $("#dl-go")&&($("#dl-go").disabled=true);
    var tg=$("#dl-target"), sug=dlFolder(downloadState.repo);     // a folder of its own, filled in until the user types one
    if(tg&&sug&&(!tg.value||tg.value===downloadState.autoTarget)){ tg.value=downloadState.target=downloadState.autoTarget=sug; } }
  else if(id==="dl-label"){ downloadState.label=e.target.value.trim(); var tg2=$("#dl-target"), sug2=dlFolder(downloadState.repo);
    if(tg2&&sug2&&(!tg2.value||tg2.value===downloadState.autoTarget)){ tg2.value=downloadState.target=downloadState.autoTarget=sug2; } }
  else if(id==="dl-target"){ downloadState.target=e.target.value; }
  else if(id==="dl-confirm"){ downloadState.confirm=e.target.checked; $("#dl-go").disabled=!(downloadState.preview&&(!downloadState.preview.large||downloadState.confirm)); }
});
$("#dlbody").addEventListener("click",function(e){
  var t=e.target.closest("button"); if(!t) return;
  if(t.hasAttribute("data-dk")){ downloadState.what=t.getAttribute("data-dk"); downloadState.preview=null; downloadState.msg="";
    if(downloadState.target&&downloadState.target===downloadState.autoTarget) downloadState.target=downloadState.autoTarget=dlFolder(downloadState.repo);
    renderDl(); return; }
  if(t.id==="hf-in"){
    var key=($("#hf-key").value||"").trim(); downloadState.hfmsg=""; t.disabled=true;
    postLaunch({kind:"hf",action:"login",key:key}).then(function(r){ $("#hf-key")&&($("#hf-key").value=""); if(r.j&&r.j.signed_in){ downloadState.hf=r.j; downloadState.hfmsg=""; toast("Signed in to Hugging Face"+(r.j.user?" as "+r.j.user:"")+"."); } else downloadState.hfmsg=(r.j&&r.j.error)||"Could not sign in."; renderDl(); }).catch(function(){ downloadState.hfmsg="The page could not reach the hub."; renderDl(); });
    return;
  }
  if(t.id==="hf-out"){ postLaunch({kind:"hf",action:"logout"}).then(function(r){ downloadState.hf={signed_in:false}; downloadState.hfmsg=""; renderDl(); toast("Signed out of Hugging Face."+((r.j&&r.j.note)?" "+r.j.note:"")); }); return; }
  if(t.id==="dl-prev"||t.id==="dl-recheck"){
    downloadState.msg=""; downloadState.preview=null; downloadState.busy=true; t.disabled=true; t.textContent="Checking …";
    postLaunch({kind:"download",action:"preview",what:downloadState.what,repo:downloadState.repo.trim(),revision:""}).then(function(r){ downloadState.busy=false; if(r.j&&r.j.preview){ downloadState.preview=r.j.preview; downloadState.confirm=false; } else downloadState.msg=(r.j&&r.j.error)||"Could not check that repository."; renderDl(); }).catch(function(){ downloadState.busy=false; downloadState.msg="The page could not reach the hub."; renderDl(); });
    return;
  }
  if(t.id==="dl-go"){
    downloadState.msg=""; t.disabled=true;
    postLaunch({kind:"download",action:"start",what:downloadState.what,repo:downloadState.repo.trim(),revision:"",target:downloadState.target.trim(),confirm_large:downloadState.confirm,label:downloadState.what==="dataset"?(downloadState.label||""):""}).then(function(r){
      if(r.j&&r.j.task){ TASK=r.j.task; TASKS=r.j.tasks||[r.j.task]; downloadState.preview=null; downloadState.confirm=false; downloadState.repo=""; downloadState.target=""; var pg=downloadState.what==="model"?"registry":"datasets"; $("#dlbox").close(); go(pg); showTask(); watchTask(); toast("Download started."); } else { downloadState.msg=(r.j&&r.j.error)||"Could not start the download."; renderDl(); }
    }).catch(function(){ downloadState.msg="The page could not reach the hub."; renderDl(); });
    return;
  }
  if(t.id==="dl-clear"){ postLaunch({kind:"download",action:"clear"}).then(function(r){ TASKS=(r.j&&r.j.tasks)||[]; TASK=TASKS.length?TASKS[TASKS.length-1]:{state:"idle"}; showTask(); }); return; }
  if(t.hasAttribute("data-dl-cancel")){ postLaunch({kind:"download",action:"cancel",id:t.getAttribute("data-dl-cancel")}).then(function(){ watchTask(); }); return; }
});

var datasetDraft={name:"",path:"",note:"",msg:""};
function dataRows(){
  var ds=(pathOpts&&pathOpts.datasets)||[], rows=[], n=0, cnt={all:0,tokenized:0,raw:0}, hits=[];
  ds.forEach(function(d){ d.versions.forEach(function(v,i){
    n++;
    var isClean=(v.source&&v.source.type==="cleaned")||/^Cleaned from /.test(v.note||""), kind=v.kind==="tokenized"?"tokenized":"raw";
    cnt.all++; cnt[kind]++;
    if(rfHit("d",[d.name,"v"+v.version,v.label,v.note,v.path,v.source&&v.source.repo,v.layout,v.tokenizer].join(" "),kind,isClean?"cleaned":v.source&&v.source.type==="huggingface"?"huggingface":v.source&&v.source.type==="upload"?"upload":"folder")) hits.push({d:d,v:v,i:i});
  }); });
  var prevD=null;
  pageOf("d",hits).forEach(function(h){ var d=h.d, v=h.v, i=h.i, first=prevD!==d; prevD=d;
    var src=v.source&&v.source.type==="huggingface"?"Hugging Face "+esc(v.source.repo)+(v.source.revision&&v.source.revision!=="main"?" @ "+esc(v.source.revision):""):'<span class="mono" title="'+esc(v.path)+'">'+esc((v.path||"").split("/").slice(-2).join("/"))+'</span>';
    var cleaned=(v.source&&v.source.type==="cleaned")||/^Cleaned from /.test(v.note||"");
    if(cleaned) src='Cleaned from <span class="mono" title="'+esc((v.source&&v.source.from)||v.note)+'">'+esc((((v.source&&v.source.from)||(v.note||"").replace(/^Cleaned from (\S+).*/,"$1"))||"").split("/").filter(Boolean).slice(-1)[0]||"")+'</span>';
    var content=[v.kind==="tokenized"?"tokenised":cleaned?"cleaned":"raw",v.layout||"",v.rows!=null?Number(v.rows).toLocaleString()+" rows":"",v.seq_len?"seq "+v.seq_len:"",v.tokenizer||"",formatBytes(v.bytes),partsLine(v.parts)].filter(Boolean).join(" · ");
    rows.push('<tr data-side="data|'+esc(d.name)+'|'+v.version+'"><td>'+(first?'<b>'+esc(d.name)+'</b>':'')+'</td><td>v'+v.version+(v.label?' <b>'+esc(v.label)+'</b>':'')+(i===0?' <span class="chip">latest</span>':'')+'<div class="muted" style="font-size:13px">'+ago(v.created)+'</div></td><td class="muted">'+esc(content)+(v.note?'<div title="'+esc(v.note)+'" style="font-size:13px">'+esc(v.note.length>70?v.note.slice(0,70)+"…":v.note)+'</div>':"")+'</td><td class="muted">'+src+'</td>'+
      '<td class="dact"><div class="runact">'+(function(){ var a=' data-n="'+esc(d.name)+'" data-v="'+v.version+'"';
        return '<button type="button" class="ria" data-dv="rows"'+a+' aria-label="View rows" title="View rows">'+ic("eye")+'</button>'+
          '<button type="button" class="ria" data-dv="edit"'+a+' aria-label="Edit" title="Edit">'+ic("pen")+'</button>'+
          '<button type="button" class="ria rdel" data-dv="delete"'+a+' aria-label="Delete" title="'+(v.deletable?"Delete this version and its files":"Delete this version from the list. Its files are outside your run folder or shared, so they stay")+'">'+ic("trash")+'</button>'+
          rowMenu("d|"+d.name+"|"+v.version,['<button type="button" class="btn small" data-dv="verify"'+a+'>Verify</button>']
            .concat(v.kind!=="tokenized"?['<button type="button" class="btn small" data-dv="tok"'+a+' data-p="'+esc((v.parts&&v.parts.train)||v.path)+'" data-pv="'+esc((v.parts&&v.parts.val)||"")+'" data-lay="'+esc(v.layout||"")+'">Tokenise</button>']:[])
            .concat(i===0?['<button type="button" class="btn small" data-dv="new"'+a+' data-p="'+esc(v.path)+'">New version</button>']:[])); })()+'</div></td></tr>');
  });
  $("#datacount").textContent=n; rfTabs("d",cnt);
  if(!rows.length&&n) return '<tr><td colspan="5" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>';
  return rows.length?rows.join(""):(TASKS.some(function(t){ return t.kind==="download"&&t.what==="dataset"&&live(t); })?'':'<tr><td colspan="5" class="muted" style="text-align:center;padding:22px">No dataset is registered yet.</td></tr>');
}
function renderData(){ $("#datarows").innerHTML=dataRows(); renderRegSum(); showTask(); sideMark(); }
function renderDataDlg(){
  var names=((pathOpts&&pathOpts.datasets)||[]).map(function(d){return d.name});
  $("#databody").innerHTML='<div class="dlrow"><label for="dv-path">Folder or file</label><input id="dv-path" type="text" data-path="data" value="'+esc(datasetDraft.path)+'" placeholder="/scratch/<project>/<you>/data/train.jsonl" spellcheck="false" autocomplete="off"><div class="sub">A tokenised cache folder, or your raw data. Every file is read once to fingerprint it, in the background. Files or folders named train, validation (val, dev) and test inside it are kept apart as those parts.</div></div>'+
    '<div class="dlrow"><label for="dv-val">Validation (optional)</label><input id="dv-val" type="text" data-path="data" value="'+esc(datasetDraft.val||"")+'" placeholder="when it is not inside the folder above" spellcheck="false" autocomplete="off"></div>'+
    '<div class="dlrow"><label for="dv-test">Test (optional)</label><input id="dv-test" type="text" data-path="data" value="'+esc(datasetDraft.test||"")+'" placeholder="when it is not inside the folder above" spellcheck="false" autocomplete="off"><div class="sub">Held out: training never reads it. Score the finished model on it under Evaluation.</div></div>'+
    '<div class="dlrow"><label><input id="dv-holdon" type="checkbox"'+(datasetDraft.hold?" checked":"")+'> Hold out the missing parts from the training rows</label>'+
      '<div class="chips" style="'+(datasetDraft.hold?"":"display:none;")+'margin-top:8px" id="dv-holdpct"><input id="dv-hval" type="number" min="0" max="49" step="0.5" value="'+esc(datasetDraft.hval!=null?datasetDraft.hval:2)+'" style="width:80px"><span class="muted">% validation</span><input id="dv-htest" type="number" min="0" max="49" step="0.5" value="'+esc(datasetDraft.htest!=null?datasetDraft.htest:2)+'" style="width:80px;margin-left:12px"><span class="muted">% test</span></div>'+
      '<div class="sub">Only the parts the data does not have yet are made, the same way every time, into _splits/held next to it. Works on row files up to 4 GB and on pictures in class folders; for bigger data use More, Split data.</div></div>'+
    '<div class="dlrow"><label for="dv-name">Name</label><input id="dv-name" type="text" list="dv-names" value="'+esc(datasetDraft.name)+'" placeholder="Filled in from the folder" spellcheck="false" autocomplete="off"><datalist id="dv-names">'+names.map(function(n){return '<option value="'+esc(n)+'">'}).join("")+'</datalist><div class="sub">Letters, digits, . _ - . Pick an existing name from the list to add a new version of it.</div></div>'+
    '<div class="dlrow"><label for="dv-note">Note (optional)</label><textarea id="dv-note" rows="2" maxlength="2000" placeholder="What changed in this version">'+esc(datasetDraft.note)+'</textarea></div>'+
    (datasetDraft.msg?'<div style="color:var(--bad)">'+esc(datasetDraft.msg)+'</div>':"");
  tipify($("#databody"));
  $("#datago").disabled=false;
}
function openData(name,path){ datasetDraft={name:name||"",path:path||"",note:"",msg:"",named:!!name}; renderDataDlg(); $("#databox").showModal(); }
$("#dataclose").addEventListener("click",function(){ $("#databox").close(); });
$("#databody").addEventListener("input",function(e){ var id=e.target.id; if(id==="dv-name"){ datasetDraft.name=e.target.value; datasetDraft.named=!!e.target.value; } else if(id==="dv-path"){ datasetDraft.path=e.target.value;
    if(!datasetDraft.named){ var base=e.target.value.replace(/\/+$/,"").split("/").pop().replace(/\.(jsonl?|parquet|csv|arrow|txt)$/i,"").replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^[-.]+/,"").slice(0,64); datasetDraft.name=base; var ni=$("#dv-name"); if(ni) ni.value=base; } } else if(id==="dv-note") datasetDraft.note=e.target.value;
    else if(id==="dv-val") datasetDraft.val=e.target.value; else if(id==="dv-test") datasetDraft.test=e.target.value; else if(id==="dv-hval") datasetDraft.hval=e.target.value; else if(id==="dv-htest") datasetDraft.htest=e.target.value; });
$("#databody").addEventListener("change",function(e){ if(e.target.id==="dv-holdon"){ datasetDraft.hold=e.target.checked; $("#dv-holdpct").style.display=e.target.checked?"":"none"; } });
$("#datago").addEventListener("click",function(){
  $("#datago").disabled=true; datasetDraft.msg="";
  var D=datasetDraft, f={kind:"dataset",action:"add",name:D.name.trim(),path:D.path.trim(),note:D.note};
  if((D.val||"").trim()) f.val_path=D.val.trim(); if((D.test||"").trim()) f.test_path=D.test.trim();
  if(D.hold){ f.hold_val=D.hval!=null?D.hval:2; f.hold_test=D.htest!=null?D.htest:2; }
  postLaunch(f).then(function(r){
    if(r.j&&r.j.task){ TASK=r.j.task; $("#databox").close(); showTask(); watchTask(); if(r.j.warning) toast(r.j.warning); else if(r.j.parts) toast("Registering with "+partsText(r.j.parts)+"."); } else { datasetDraft.msg=(r.j&&r.j.error)||"Could not register that."; renderDataDlg(); }
  }).catch(function(){ datasetDraft.msg="The page could not reach the hub."; renderDataDlg(); });
});
/* New version opens in the side panel too: register the current files of a folder as the next version */
function newVersion(n,ver,path){
  var f=findData(n,ver); if(!f){ openData(n,path); return; }
  var next=Math.max.apply(null,f.d.versions.map(function(x){ return +x.version||0; }))+1;
  sideOpen({key:"data|"+n+"|"+ver,sub:"New version · v"+next,title:n,editing:true,
    html:'<div class="pedit"><div class="srow"><label class="lbl req" for="nv-path">Folder or file</label><input id="nv-path" type="text" data-path="data" value="'+esc(path||"")+'" spellcheck="false" autocomplete="off"><div class="sub">Every file is read once to fingerprint it, in the background. Unchanged files give no new version.</div></div>'+
      '<div class="srow"><label class="lbl" for="nv-note">Note (optional)</label><textarea id="nv-note" rows="4" maxlength="2000" style="width:100%" placeholder="What changed in this version"></textarea></div>'+
      '<div id="nv-msg" class="sub" style="color:var(--danger,#da1e28)"></div></div>',
    actions:[xb("",'id="nv-save" data-n="'+esc(n)+'" data-v="'+esc(ver)+'"',"Register v"+next),xb("x2",'id="nv-cancel" data-n="'+esc(n)+'" data-v="'+esc(ver)+'"',"Cancel")]});
  tipify($("#rpbody"));
}
document.addEventListener("click",function(e){
  var t=e.target.closest&&e.target.closest("#nv-save,#nv-cancel"); if(!t) return;
  var n=t.getAttribute("data-n"), ver=t.getAttribute("data-v");
  if(t.id==="nv-cancel"){ analyseData(n,ver); return; }
  var path=$("#nv-path").value.trim(); if(!path){ $("#nv-msg").textContent="Give the folder or file to register."; return; }
  t.disabled=true; $("#nv-msg").textContent="";
  postLaunch({kind:"dataset",action:"add",name:n,path:path,note:$("#nv-note").value}).then(function(r){
    t.disabled=false;
    if(r.j&&r.j.task){ TASK=r.j.task; if(RS) RS.editing=false; analyseData(n,ver); showTask(); watchTask(); }
    else $("#nv-msg").textContent=(r.j&&r.j.error)||"Could not register that.";
  }).catch(function(){ t.disabled=false; $("#nv-msg").textContent="The page could not reach the hub."; });
});
function dataAct(e){
  var t=e.target.closest("button[data-dv]"); if(!t) return;
  var a=t.getAttribute("data-dv"), n=t.getAttribute("data-n");
  if(a==="new"){ closeRowMenus(); newVersion(n,t.getAttribute("data-v"),t.getAttribute("data-p")); return; }
  if(a==="tok"){ closeRowMenus(); var rf=launchForm.rc, lay=t.getAttribute("data-lay")||"";
    launchForm.hours=""; rf.prepOnly=true; rf.dataMode="raw"; rf.raw.train=t.getAttribute("data-p"); rf.raw.val=t.getAttribute("data-pv")||""; rf.raw.pick=n+" v"+t.getAttribute("data-v"); rf.raw.format="";
    if(lay==="image_folder"){ rf.kind="multimodal"; rf.raw.format="caption"; if(rf.mods.indexOf("image")<0) rf.mods=["image"]; }
    else if(["chatml","alpaca","sharegpt","prompt_completion","dolly","qa","scored_response","tool_calling","reasoning"].indexOf(lay)>=0) rf.raw.format=lay;
    openStart("recipe"); return; }
  if(a==="verify"){ closeRowMenus(); postLaunch({kind:"dataset",action:"verify",name:n,version:t.getAttribute("data-v")}).then(function(r){ var j=r.j||{};
    if(j.error){ toast(j.error); return; }
    if(j.available){ var sm=t.closest(".rowmenu"), tb=(sm&&sm.querySelector("summary"))||t; if(tb.isConnected) copiedTick(tb,"Verified"); return; }   /* the tick on the row says it */
    toast(n+" v"+j.version+": not found in "+j.path+(j.problem?" ("+j.problem+")":(j.files===0?" (the folder is empty)":""))); }).catch(function(){ toast("The page could not reach the hub."); }); return; }
  if(a==="edit"){ closeRowMenus(); editData(n,t.getAttribute("data-v")); return; }
  if(a==="rows"){ closeRowMenus(); viewRows(n,t.getAttribute("data-v"),0); return; }
  if(a==="delete"){
    postLaunch({kind:"dataset",action:"delete",name:n,version:t.getAttribute("data-v")}).then(function(r){ var j=r.j||{};
      toast(j.deleted?"Deleted "+n+" v"+j.version+" and its files.":j.removed?"Deleted "+n+" v"+j.version+" from the list. Its files stay: "+j.why+".":(j.error||"Could not delete that."),j.deleted?{check:true}:undefined);
      if(j.removed&&RS&&RS.key==="data|"+n+"|"+j.version) sideClose(); loadModels(); });
    return;
  }
  if(a==="remove"){
    if(t.getAttribute("data-sure")!=="1"){ var keep=t.innerHTML; t.setAttribute("data-sure","1"); t.innerHTML='Sure? Remove'; setTimeout(function(){ t.removeAttribute("data-sure"); t.innerHTML=keep; },4000); return; }
    postLaunch({kind:"dataset",action:"remove",name:n,version:t.getAttribute("data-v")}).then(function(r){ toast(r.j&&r.j.removed?"Removed "+n+" v"+r.j.version+" from the list. The files were not touched.":((r.j&&r.j.error)||"Could not remove that.")); loadModels(); });
  }
}
$("#datarows").addEventListener("click",dataAct); $("#rpanel").addEventListener("click",dataAct);

/* Edit opens in the side panel itself: the form replaces the details, Cancel goes back to them. The panel does not refresh while editing. */
function editData(n,ver){
  var f=findData(n,ver); if(!f) return;
  sideOpen({key:"data|"+n+"|"+ver,sub:"Edit dataset · v"+ver,title:n,editing:true,
    html:'<div class="pedit"><div class="srow"><label class="lbl req" for="de-name">Name</label><input id="de-name" type="text" maxlength="64" value="'+esc(n)+'"><div class="sub">Renames every version of this dataset. Letters, digits, _, - and . only. Runs already finished keep the old name in their records.</div></div>'+
    '<div class="srow"><label class="lbl" for="de-label">Version name for v'+esc(ver)+'</label><input id="de-label" type="text" maxlength="40" value="'+esc(f.v.label||"")+'" placeholder="for example march-2026"><div class="sub">Optional. Shown beside the version number.</div></div>'+
    '<div class="srow"><label class="lbl" for="de-note">Note for v'+esc(ver)+'</label><textarea id="de-note" rows="5" maxlength="2000" style="width:100%">'+esc(f.v.note||"")+'</textarea></div>'+
    '<div id="de-msg" class="sub" style="color:var(--danger,#da1e28)"></div></div>',
    actions:[xb("",'id="de-save" data-n="'+esc(n)+'" data-v="'+esc(ver)+'"',"Save"),xb("x2",'id="de-cancel" data-n="'+esc(n)+'" data-v="'+esc(ver)+'"',"Cancel")]});
  tipify($("#rpbody")); var i=$("#de-name"); if(i) i.focus();
}
document.addEventListener("click",function(e){
  var t=e.target.closest&&e.target.closest("#de-save,#de-cancel"); if(!t) return;
  var n=t.getAttribute("data-n"), ver=t.getAttribute("data-v");
  if(t.id==="de-cancel"){ analyseData(n,ver); return; }
  var nn=$("#de-name").value.trim(); t.disabled=true;
  postLaunch({kind:"dataset",action:"edit",name:n,version:ver,new_name:nn,note:$("#de-note").value,label:$("#de-label").value.trim()}).then(function(r){
    t.disabled=false;
    if(r.j&&r.j.ok){ toast(r.j.renamed?"Renamed "+n+" to "+r.j.name+".":"Saved."); var nm=r.j.name||nn||n;
      RS.editing=false; loadModels().then(function(){ if(findData(nm,ver)) analyseData(nm,ver); else sideClose(); }); }
    else $("#de-msg").textContent=(r.j&&r.j.error)||"Could not save that.";
  }).catch(function(){ t.disabled=false; $("#de-msg").textContent="The page could not reach the hub."; });
});
/* a picture, sound or video in a dataset row: a View button; the file is fetched whole, then shown in a viewer over the rows.
   Fetching first (not streaming from the server) works for every type behind any tunnel, and a refusal shows the server's own reason. */
function mediaUrl(n,v,row,c){ return "api/media?name="+encodeURIComponent(n)+"&version="+encodeURIComponent(v)+"&row="+row+"&col="+encodeURIComponent(c); }
var MKINDW={image:"picture",audio:"sound",video:"video"};
function mediaCell(n,v,row,c,kind,text){
  return '<button type="button" class="btn small" data-mview="'+esc(mediaUrl(n,v,row,c))+'" data-mkind="'+esc(kind)+'" data-mtitle="'+esc(c+" · row "+row)+'" title="'+esc(typeof text==="string"?text:"")+'">View</button>';
}
function mediaClose(){ document.querySelectorAll(".mbig").forEach(function(o){ if(o._url) URL.revokeObjectURL(o._url); o.remove(); }); }
function mediaOpen(b){
  mediaClose();
  var kind=b.getAttribute("data-mkind"), o=document.createElement("div"); o.className="mbig";
  o.innerHTML='<div class="mbox" role="dialog" aria-label="'+esc(b.getAttribute("data-mtitle"))+'"><div class="mhd"><b>'+esc(b.getAttribute("data-mtitle"))+'</b><span class="grow"></span><span class="mdl"></span><button type="button" class="ibtn mx" aria-label="Close">'+ic("close")+'</button></div><div class="mbody"><div class="muted">Loading the '+(MKINDW[kind]||"file")+'…</div></div></div>';
  var ab=$("#anabox"); ((ab&&ab.open)?ab:document.body).appendChild(o);       /* inside the rows dialog when it is open (it sits on top of the page) */
  var body=o.querySelector(".mbody"), fname="file";
  fetch(b.getAttribute("data-mview"),{credentials:"same-origin"}).then(function(r){
    var cd=r.headers.get("Content-Disposition")||"", m=/filename="([^"]+)"/.exec(cd); if(m) fname=m[1];
    if(!r.ok) return r.text().then(function(t){ throw new Error(t||"The file could not be read."); });
    return r.blob();
  }).then(function(blob){
    if(!o.isConnected) return;
    var u=URL.createObjectURL(blob); o._url=u;
    o.querySelector(".mdl").innerHTML='<a class="btn small" href="'+u+'" download="'+esc(fname)+'">Download</a>';
    var el=kind==="image"?'<img alt="" src="'+u+'">':kind==="audio"?'<audio controls autoplay src="'+u+'"></audio>':'<video controls autoplay src="'+u+'"></video>';
    body.innerHTML=el+'<div class="mcap">'+esc(fname)+' · '+formatBytes(blob.size)+'</div>';
    var me=body.querySelector("img,audio,video");
    me.addEventListener("error",function(){ body.innerHTML='<div class="note-card">This browser cannot show this '+(MKINDW[kind]||"file")+' ('+esc(blob.type||"unknown type")+'). Use Download to open it on your computer.</div>'; });
  }).catch(function(err){ if(o.isConnected) body.innerHTML='<div class="note-card">'+esc(String(err&&err.message||err||"The file could not be read.").slice(0,300))+'</div>'; });
}
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-mview]"); if(b){ e.preventDefault(); mediaOpen(b); return; }
  if(e.target.closest&&e.target.closest(".mbig .mx")){ mediaClose(); return; }
  if(e.target.classList&&e.target.classList.contains("mbig")) mediaClose();
});
document.addEventListener("keydown",function(e){ if(e.key==="Escape"&&document.querySelector(".mbig")) mediaClose(); });
function viewRows(n,v,off){
  mediaClose();
  openAna("Rows: "+n+" v"+v,'<div class="note-card">Reading rows…</div>');
  postLaunch({kind:"dataset",action:"rows",name:n,version:v,offset:off,limit:20}).then(function(r){
    var j=r.j||{};
    if(!j.rows){ $("#anabody").innerHTML='<div class="note-card">'+esc(j.error||"Could not read the rows.")+'</div>'; return; }
    if(!j.rows.length){ $("#anabody").innerHTML='<div class="note-card">No rows here.</div>'; return; }
    var first=j.rows[0]["#"], last=j.rows[j.rows.length-1]["#"];
    var nav='<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px"><span class="muted">Rows '+first.toLocaleString()+'–'+last.toLocaleString()+(j.total!=null?' of '+Number(j.total).toLocaleString():'')+'</span><span style="flex:1"></span>'+
      '<button class="btn small" type="button" data-rowsnav="'+Math.max(0,off-20)+'"'+(off>0?'':' disabled')+'>Previous</button>'+
      '<button class="btn small" type="button" data-rowsnav="'+(off+20)+'"'+(j.more?'':' disabled')+'>Next</button></div>';
    var cell=function(x){ return x==null?'<span class="muted">–</span>':esc(typeof x==="string"?x:JSON.stringify(x)); };
    var tbl='<div style="overflow:auto;max-height:65vh;border:1px solid var(--border)"><table class="rowsview"><thead><tr>'+j.columns.map(function(c){ return '<th>'+esc(c)+'</th>'; }).join("")+'</tr></thead><tbody>'+
      j.rows.map(function(row){ return '<tr>'+j.columns.map(function(c){ var mk=row._media&&row._media[c]; return '<td'+(c==="#"?' class="num muted"':'')+'>'+(mk?mediaCell(n,v,row["#"],c,mk,row[c]):cell(row[c]))+'</td>'; }).join("")+'</tr>'; }).join("")+'</tbody></table></div>';
    $("#anabody").innerHTML=nav+tbl; $("#anabody").setAttribute("data-rows",JSON.stringify([n,v]));
  }).catch(function(){ $("#anabody").innerHTML='<div class="note-card">The page could not reach the hub.</div>'; });
}
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-rowsnav]"); if(!b||b.disabled) return;
  var nv=JSON.parse($("#anabody").getAttribute("data-rows")||"null"); if(nv) viewRows(nv[0],nv[1],+b.getAttribute("data-rowsnav"));
});

/* ---- analyse a saved model or a data version ---- */
function kv(k,v){ return '<tr><td class="muted" style="padding:4px 14px 4px 0;white-space:nowrap">'+esc(k)+'</td><td>'+v+'</td></tr>'; }
function analysisCard(title,body){ return '<div class="dlcard"><b>'+esc(title)+'</b><div style="margin-top:6px">'+body+'</div></div>'; }
function findRun(id){ return (state&&state.runs||[]).filter(function(r){ return r.run_id===id; })[0]; }
function findData(name,ver){
  var d=((pathOpts&&pathOpts.datasets)||[]).filter(function(x){ return x.name===name; })[0]; if(!d) return null;
  var v=d.versions.filter(function(x){ return String(x.version)===String(ver); })[0];
  return v?{d:d,v:v}:null;
}
function runLink(r){ return (PROXY&&!(state.portal&&state.portal.mlflow))?esc(r.name):'<a href="'+esc(runUrl(r))+'" target="_blank" rel="noopener">'+esc(r.name)+'</a>'; }
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-rv=remove]"); if(!b) return;
  if(b.getAttribute("data-sure")!=="1"){ b.setAttribute("data-sure","1"); b.textContent="Sure? Remove"; setTimeout(function(){ if(b.isConnected){ b.removeAttribute("data-sure"); b.textContent="Remove"; } },4000); return; }
  var n=b.getAttribute("data-n"), v=b.getAttribute("data-v");
  postLaunch({kind:"regmodel",action:"remove",name:n,version:v}).then(function(r){ if(r.j&&r.j.ok){ toast("Removed "+n+" v"+v+" from the list. MLflow keeps the version and its files."); sideClose(); regModels=(regModels||[]).map(function(m){ return m.name!==n?m:Object.assign({},m,{refs:(m.refs||[]).filter(function(x){ return String(x.version)!==v; })}); }).filter(function(m){ return (m.refs||[]).length; }); renderDeploy(); loadModels(); } else toast((r.j&&r.j.error)||"Could not remove that."); });
});
function analyseModel(name,ver,keep){
  var m=(regModels||[]).filter(function(x){ return x.name===name; })[0]; if(!m) return;
  var refs=(m.refs||[]).slice(), ref=refs.filter(function(x){ return String(x.version)===String(ver); })[0]; if(!ref) return;
  var r=findRun(ref.run_id), h='';
  var base=(ref.base_model||"").split("/").filter(Boolean).pop();
  var facts=kv("Base model",esc(base||"–"))+kv("Trained in run",r?runLink(r):'<span class="mono">'+esc(String(ref.run_id).slice(0,12))+'</span> <span class="muted">(not in this store)</span>');
  if(r){
    facts+=kv("Run state",runBadge(r)+(r.started?' <span class="muted">started '+ago(r.started)+'</span>':""))+kv("Training time",r.duration_s!=null?dur(r.duration_s):"–")+(r.group?kv("Group",esc(r.group)):"")+(r.job?kv("Slurm job",'<span class="mono">#'+esc(r.job)+'</span>'):"");
    h+=analysisCard("How it was made",'<table>'+facts+'</table>');
    var mt=kv("Final training loss",formatNumber(r.loss,3))+kv("Best eval loss",formatNumber(r.eval_loss,3))+(r.eval_acc!=null?kv("Eval accuracy",formatNumber(100*r.eval_acc,1)+" %"):"")+(r.mfu!=null?kv("GPU use (MFU)",formatNumber(r.mfu,1)+" %"):"")+(r.energy_kwh!=null?kv("GPU energy",formatEnergy(r.energy_kwh)+(r.avg_kw!=null?' <span class="muted">at '+formatNumber(r.avg_kw,2)+' kW on average</span>':"")):"");
    h+=analysisCard("Results during training",'<table>'+mt+'</table>');
    var sc=r.lm_scores||{}, keys=Object.keys(sc);
    h+=analysisCard("Benchmarks",keys.length?'<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This model</th><th class="num">Change</th></tr></thead><tbody>'+keys.map(function(k){
        var b=sc[k].base, t=sc[k].tuned, dl=(b!=null&&t!=null)?t-b:null;
        return '<tr><td>'+esc(k.replace(/_/g," "))+'</td><td class="num">'+(b!=null?formatNumber(100*b,1):"–")+'</td><td class="num">'+(t!=null?formatNumber(100*t,1):"–")+'</td><td class="num"'+(dl!=null?' style="color:var(--'+(dl>0.005?"ok":dl<-0.005?"bad":"muted")+')"':"")+'>'+(dl!=null?(dl>=0?"+":"")+formatNumber(100*dl,1):"–")+'</td></tr>';
      }).join("")+'</tbody></table>':'<span class="muted">Not benchmarked yet. Use Benchmark on the row to test it against its base model.</span>');
    var dsr=r.dataset?'<b>'+esc(r.dataset.name)+' v'+esc(r.dataset.version)+'</b> '+' <button class="btn small" data-ana="data" data-n="'+esc(r.dataset.name)+'" data-v="'+esc(r.dataset.version)+'" type="button" style="margin-left:8px">Analyse this data</button>':'<span class="muted">This run did not record a registered dataset.</span>';
    h+=analysisCard("Trained on",dsr);
  } else h+=analysisCard("How it was made",'<table>'+facts+'</table>');
  var others=refs.filter(function(x){ return String(x.version)!==String(ref.version); });
  if(others.length) h+=analysisCard("Other versions of "+name,'<table><thead><tr><th style="text-align:left">Version</th><th style="text-align:left">Aliases</th><th class="num">Eval loss</th><th></th></tr></thead><tbody>'+others.map(function(x){
      return '<tr><td>v'+esc(x.version)+'</td><td>'+(x.aliases||[]).map(function(a){ return '<span class="chip">'+esc(a)+'</span>'; }).join(" ")+'</td><td class="num">'+esc(x.eval_loss||"–")+'</td><td><button class="btn small" data-ana="model" data-n="'+esc(name)+'" data-v="'+esc(x.version)+'" type="button">Details</button></td></tr>';
    }).join("")+'</tbody></table>');
  var acts=[], full=((pathOpts&&pathOpts.model_dirs)||[]).filter(function(d){ return d.source==="merged"&&d.run===ref.run_id; });
  if(full.length) h=analysisCard("Saved as full model",'<table>'+full.map(function(d){ return kv(d.name,'<span class="mono" style="word-break:break-all">'+esc(d.path)+'</span>'); }).join("")+'</table>')+h;
  if(r&&r.has_model){ acts.push(xb("",'data-start="serve" data-run="'+esc(ref.run_id)+'"',"Chat"),xb("x2",'data-start="eval" data-run="'+esc(ref.run_id)+'"',"Benchmark")); }
  if(r&&r.has_model&&(r.eval_loss!=null||(r.lm_scores&&Object.keys(r.lm_scores).length))) acts.push(xb("x2",'data-start="tools" data-tool="export" data-run="'+esc(ref.run_id)+'"',"Save as full model"));
  acts.push(xb("danger",'data-rv="remove" data-n="'+esc(name)+'" data-v="'+esc(ref.version)+'" title="Take this version off the list. MLflow keeps it and its adapter files."',"Remove"));
  sideOpen({key:"model|"+name+"|"+ref.version,sub:"Trained model · v"+ref.version,title:name,tags:(ref.aliases||[]).map(function(a){ return '<span class="chip">'+esc(a)+'</span>'; }).join(" "),note:ref.note,html:h,actions:acts,keep:keep});
}
function analyseData(name,ver,keep){
  var f=findData(name,ver); if(!f) return; var v=f.v, d=f.d;
  var h='';
  var src=v.source&&v.source.type==="huggingface"?"Hugging Face "+esc(v.source.repo)+(v.source.revision&&v.source.revision!=="main"?" @ "+esc(v.source.revision):""):v.source&&v.source.type==="upload"?"Uploaded from your computer":"Your own files";
  var facts=kv("Kind",v.kind==="tokenized"?"tokenised":((v.source&&v.source.type==="cleaned")||/^Cleaned from /.test(v.note||""))?"cleaned":"raw")+(v.label?kv("Version name",esc(v.label)):"")+(v.layout?kv("Layout",esc(v.layout)):"")+(v.rows!=null?kv("Rows",Number(v.rows).toLocaleString()):"")+(v.seq_len?kv("Sequence length",esc(v.seq_len)):"")+(v.tokenizer?kv("Tokenizer",esc(v.tokenizer)):"")+kv("Size",formatBytes(v.bytes))+kv("Registered",ago(v.created))+kv("Source",src)+kv("Folder",'<span class="mono" style="word-break:break-all">'+esc(v.path||"")+'</span>');
  h+=analysisCard("What it holds",'<table>'+facts+'</table>');
  var idx=d.versions.indexOf(v), prev=d.versions[idx+1];       // versions are listed newest first
  if(prev){
    var dr=(v.rows!=null&&prev.rows!=null)?v.rows-prev.rows:null, db=(v.bytes!=null&&prev.bytes!=null)?v.bytes-prev.bytes:null;
    h+=analysisCard("Compared with v"+esc(prev.version),'<table>'+(dr!=null?kv("Rows",(dr>=0?"+":"")+dr.toLocaleString()):"")+(db!=null?kv("Size",(db>=0?"+":"-")+formatBytes(Math.abs(db))):"")+kv("Registered",ago(prev.created)+" (previous)")+'</table>');
  }
  var runs=(state&&state.runs||[]).filter(function(r){ return r.dataset&&r.dataset.name===name&&String(r.dataset.version)===String(v.version); });
  var saved={}; (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(x){ (saved[x.run_id]=saved[x.run_id]||[]).push(m.name+" v"+x.version); }); });
  h+=analysisCard("Runs that trained on it ("+runs.length+")",runs.length?'<table><thead><tr><th style="text-align:left">Run</th><th style="text-align:left">State</th><th class="num">Eval loss</th><th style="text-align:left">Saved as</th></tr></thead><tbody>'+runs.map(function(r){
      return '<tr><td>'+runLink(r)+'</td><td>'+runBadge(r)+'</td><td class="num">'+formatNumber(r.eval_loss,3)+'</td><td>'+((saved[r.run_id]||[]).map(function(n){ return '<span class="chip">'+esc(n)+'</span>'; }).join(" ")||'<span class="muted">–</span>')+'</td></tr>';
    }).join("")+'</tbody></table>':'<span class="muted">No run has recorded this version yet.</span>');
  h+=analysisCard("All versions of "+name,'<table><thead><tr><th style="text-align:left">Version</th><th class="num">Rows</th><th class="num">Size</th><th style="text-align:left">Registered</th><th></th></tr></thead><tbody>'+d.versions.map(function(x){
      return '<tr><td>v'+esc(x.version)+(x===d.versions[0]?' <span class="chip">latest</span>':'')+'</td><td class="num">'+(x.rows!=null?Number(x.rows).toLocaleString():"–")+'</td><td class="num">'+formatBytes(x.bytes)+'</td><td class="muted">'+ago(x.created)+'</td><td>'+(x===v?'<span class="muted">shown</span>':'<button class="btn small" data-ana="data" data-n="'+esc(name)+'" data-v="'+esc(x.version)+'" type="button">Details</button>')+'</td></tr>';
    }).join("")+'</tbody></table>');
  sideOpen({key:"data|"+name+"|"+v.version,sub:"Dataset · v"+v.version+(d.versions[0]===v?" · latest":""),title:name+(v.label?" · "+v.label:""),note:v.note,html:h,keep:keep});
}
/* ---- right-side panel for one dataset version, trained model version or model folder ---- */
var RS=null;
function sideOpen(o){
  RS=o; var keep=o.keep&&$("#rpanel .pbody")?$("#rpanel .pbody").scrollTop:0;
  $("#rpanel").innerHTML='<div class="phd"><div class="w"><small>'+esc(o.sub)+'</small><h2>'+esc(o.title)+'</h2>'+(o.tags||"")+'</div><button class="ibtn" id="rpclose" type="button" aria-label="Close details">'+ic("close")+'</button></div>'+
    (o.note?'<div class="pnote">'+esc(o.note)+'</div>':'')+'<div class="pbody" id="rpbody">'+o.html+'</div>'+(o.actions&&o.actions.length?'<div class="pfoot">'+o.actions.join("")+'</div>':'');
  document.body.classList.add("ropen"); if(keep) $("#rpanel .pbody").scrollTop=keep;
  sideMark();
}
function sideClose(){ RS=null; document.body.classList.remove("ropen"); sideMark(); }
function sideMark(){ document.querySelectorAll("tr[data-side]").forEach(function(tr){ tr.classList.toggle("on",!!RS&&tr.getAttribute("data-side")===RS.key); }); }
function sideRefresh(){
  if(!RS||!document.body.classList.contains("ropen")||RS.editing) return;     /* never wipe a form being filled in */
  var k=RS.key.split("|");
  if(k[0]==="data"){ if(findData(k[1],k[2])) analyseData(k[1],k[2],true); else sideClose(); }
  else if(k[0]==="model"){ var m=(regModels||[]).filter(function(x){ return x.name===k[1]; })[0]; if(m&&(m.refs||[]).some(function(x){ return String(x.version)===k[2]; })) analyseModel(k[1],k[2],true); else sideClose(); }
  else if(k[0]==="run"){ if(findRun(k[1])) runDetails(k[1],true); else sideClose(); }
  else if(k[0]==="eval"){ if(findRun(k[1])) evDetails(k[1],true); else sideClose(); }
  else if(k[0]==="mdir"){ if(!((pathOpts&&pathOpts.model_dirs)||[]).some(function(x){ return x.path===k[1]; })) sideClose(); }
}
function runDetails(id,keep){
  var r=findRun(id); if(!r) return;
  var facts=kv("Status",runBadge(r))+kv("Started",r.started?ago(r.started):"–")+kv("Training time",r.duration_s!=null?dur(r.duration_s):"–")+(r.job?kv("Slurm job",'<span class="mono">#'+esc(r.job)+'</span>'):"")+(r.group?kv("Group",esc(r.group)):"")+kv("Run ID",'<span class="mono" style="word-break:break-all;font-size:13px">'+esc(r.run_id)+'</span>');
  var h=analysisCard("Summary",'<table>'+facts+'</table>');
  var mt=kv("Final training loss",formatNumber(r.loss,3))+kv("Best eval loss",formatNumber(r.eval_loss,3))+(r.eval_acc!=null?kv("Eval accuracy",formatNumber(100*r.eval_acc,1)+" %"):"")+(r.mfu!=null?kv("GPU use (MFU)",formatNumber(r.mfu,1)+" %"):"")+(r.energy_kwh!=null?kv("GPU energy",formatEnergy(r.energy_kwh)+(r.avg_kw!=null?' <span class="muted">at '+formatNumber(r.avg_kw,2)+' kW on average</span>':"")):"");
  h+=analysisCard("Results",'<table>'+mt+'</table>');
  var sc=r.lm_scores||{}, keys=Object.keys(sc);
  if(keys.length) h+=analysisCard("Benchmarks",'<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This run</th><th class="num">Change</th></tr></thead><tbody>'+keys.map(function(k){
      var b=sc[k].base, t=sc[k].tuned, dl=(b!=null&&t!=null)?t-b:null;
      return '<tr><td>'+esc(k.replace(/_/g," "))+'</td><td class="num">'+(b!=null?formatNumber(100*b,1):"–")+'</td><td class="num">'+(t!=null?formatNumber(100*t,1):"–")+'</td><td class="num">'+(dl!=null?(dl>=0?"+":"")+formatNumber(100*dl,1):"–")+'</td></tr>'; }).join("")+'</tbody></table>');
  h+=analysisCard("Trained on",r.dataset?'<b>'+esc(r.dataset.name)+' v'+esc(r.dataset.version)+'</b>'+(r.dataset.status==="changed"?' <span class="muted">(the files differed from the registered version)</span>':''):'<span class="muted">This run did not record a registered dataset.</span>');
  var saved=[]; (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(x){ if(x.run_id===r.run_id) saved.push(m.name+" v"+x.version); }); });
  var full=((pathOpts&&pathOpts.model_dirs)||[]).filter(function(d){ return d.source==="merged"&&d.run===r.run_id; });
  h+=analysisCard("Saved as",(saved.length||full.length)?'<table>'+(saved.length?kv("Registered",saved.map(function(n){ return '<span class="chip">'+esc(n)+'</span>'; }).join(" ")):"")+(full.length?kv("Full model",full.map(function(d){ return '<span class="mono" title="'+esc(d.path)+'">'+esc(d.name)+'</span>'; }).join(", ")):"")+'</table>':'<span class="muted">Not registered or saved as a full model yet.</span>');
  var rid=esc(r.run_id), acts=[], done=r.status!=="RUNNING";
  if(r.has_model&&done) acts.push(xb("",'data-start="serve" data-run="'+rid+'"',"Chat"),xb("x2",'data-start="eval" data-run="'+rid+'"',"Benchmark"));
  else if((r.status==="FAILED"||r.status==="KILLED"||r.stale)&&r.job&&inStopped(r.run_id)) acts.push(xb("",'data-start="resume" data-run="'+rid+'"',"Resume"));
  if(r.has_model&&done&&!saved.length) acts.push(xb("x2",'data-start="register" data-run="'+rid+'" title="Register this run as a model"',"Register"));
  if(r.has_model&&done&&(r.eval_loss!=null||keys.length)) acts.push(xb("x2",'data-start="tools" data-tool="export" data-run="'+rid+'"',"Save as full model"));
  if(!(PROXY&&!(state.portal&&state.portal.mlflow))) acts.push('<a class="xbtn x2 xic" href="'+esc(runUrl(r))+'" target="_blank" rel="noopener" title="Open this run in MLflow" aria-label="Open this run in MLflow">'+ic("ext")+'</a>');
  if(!done?r.stale:true) acts.push(xb("danger xic",'data-rm="'+rid+'" title="Remove from the list" aria-label="Remove from the list"',ic("trash")));
  sideOpen({key:"run|"+r.run_id,sub:"Training run"+(r.job?" · #"+r.job:""),title:r.name,tags:r.group?'<span class="chip">'+esc(r.group)+'</span>':"",html:h,actions:acts,keep:keep});
}
function evDetails(id,keep){
  var r=findRun(id); if(!r) return; var sc=r.lm_scores||{}, ks=Object.keys(sc).sort(), st=evStats(r);
  var reg=[]; (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(x){ if(x.run_id===r.run_id) reg.push(m.name+" v"+x.version); }); });
  var pct=function(v){ return v==null?"–":formatNumber(100*v,1); };
  var h=analysisCard("Summary",'<table>'+kv("Tests",String(st.n))+kv("Average change",evChange(st.avg)+' <span class="muted">points vs the base model</span>')+(st.best?kv("Best gain",esc(st.best.k.replace(/_/g," "))+" "+evChange(st.best.d)):"")+(reg.length?kv("Registered as",reg.map(function(n){ return '<span class="chip">'+esc(n)+'</span>'; }).join(" ")):"")+kv("Trained",(r.started?ago(r.started):"–")+(r.job?' <span class="muted">· job #'+esc(r.job)+'</span>':""))+'</table>');
  h+=analysisCard("Scores",'<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This model</th><th class="num">Change</th></tr></thead><tbody>'+ks.map(function(k){ var x=sc[k]||{}, dl=(x.base!=null&&x.tuned!=null)?x.tuned-x.base:null;
    return '<tr><td>'+esc(k.replace(/_/g," "))+'</td><td class="num">'+pct(x.base)+'</td><td class="num"><b style="font-weight:500">'+pct(x.tuned)+'</b></td><td class="num">'+evChange(dl)+'</td></tr>'; }).join("")+'</tbody></table><div class="muted" style="font-size:13px;margin-top:8px">Scores are percent. Change is in points against the base model the run started from.</div>');
  h+=analysisCard("Training",'<table>'+kv("Final training loss",formatNumber(r.loss,3))+kv("Best eval loss",formatNumber(r.eval_loss,3))+(r.dataset?kv("Data",esc(r.dataset.name)+" v"+esc(r.dataset.version)):"")+'</table>');
  var rid=esc(r.run_id), on=!!compareSelection[r.run_id], acts=[];
  acts.push(xb(on?"x2":"",'data-cmp="'+rid+'" title="'+(on?"Take it out of the comparison":"Add it to the comparison")+'"',on?"Stop comparing":"Compare"));
  if(r.has_model) acts.push(xb("x2",'data-start="eval" data-run="'+rid+'"',"Benchmark again"),xb("x2",'data-start="serve" data-run="'+rid+'"',"Chat"));
  if(r.has_model&&!reg.length) acts.push(xb("x2",'data-start="register" data-run="'+rid+'" title="Register this run as a model"',"Register"));
  if(!(PROXY&&!(state.portal&&state.portal.mlflow))) acts.push('<a class="xbtn x2 xic" href="'+esc(runUrl(r))+'" target="_blank" rel="noopener" title="Open this run in MLflow" aria-label="Open this run in MLflow">'+ic("ext")+'</a>');
  sideOpen({key:"eval|"+r.run_id,sub:"Benchmark results",title:r.name,html:h,actions:acts,keep:keep});
}
function xb(cls,attrs,label){ return '<button class="xbtn'+(cls?" "+cls:"")+'" type="button" '+attrs+'>'+label+'</button>'; }
document.addEventListener("click",function(e){
  var t=e.target;
  if(t.closest&&t.closest("#rpclose")){ sideClose(); return; }
  var tr=t.closest&&t.closest("tr[data-side]"); if(!tr||t.closest("button,a,input,summary,details,.runact,.noteic")) return;
  var k=tr.getAttribute("data-side"); if(RS&&RS.key===k&&document.body.classList.contains("ropen")){ sideClose(); return; }
  sideOpenKey(k);
});
function sideOpenKey(k){
  var p=k.split("|"); if(p[0]==="data") analyseData(p[1],p[2]); else if(p[0]==="model") analyseModel(p[1],p[2]); else if(p[0]==="run") runDetails(p[1]); else if(p[0]==="eval") evDetails(p[1]); else if(p[0]==="person") personDetails(k.slice(7)); else modelDetails(p[1]);
}
document.addEventListener("keydown",function(e){ if(e.key==="Escape"&&RS&&!document.querySelector("dialog[open]")&&!popFor) sideClose(); });
function openAna(title,html){ $("#anatitle").textContent=title; $("#anabody").innerHTML=html; if(!$("#anabox").open) $("#anabox").showModal(); $("#anabody").scrollTop=0; }
$("#anaclose").addEventListener("click",function(){ $("#anabox").close(); });
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-ana]"); if(!b) return;
  var n=b.getAttribute("data-n"), v=b.getAttribute("data-v");
  closeRowMenus(); if(b.getAttribute("data-ana")==="model") analyseModel(n,v); else analyseData(n,v);
});

function renderRegSum(){ return; }
function renderRegSumOld(rows){
  var ds=(pathOpts&&pathOpts.datasets)||[], nv=0; ds.forEach(function(d){ nv+=d.versions.length; });
  var nm=(regModels||[]).length, mv=0; (regModels||[]).forEach(function(m){ mv+=(m.refs||[]).length; });
  var used=0; (state&&state.runs||[]).forEach(function(r){ if(r.dataset&&r.dataset.name) used++; });
  $("#regsum").innerHTML=stat("Registered models",nm,mv+(mv===1?" version":" versions"))+stat("Datasets",ds.length,nv+(nv===1?" version":" versions"))+stat("Runs with recorded data",used,"of "+((state&&state.runs)||[]).length+" runs");
}
/* ---- registered models ---- */
var regModels=null, pathOpts=null;
function loadModels(){
  return fetch("api/launch",{cache:"no-store"}).then(function(r){ return r.json(); }).then(function(o){ regModels=o.models||[]; pathOpts=o; renderModels(); renderMenus(); renderData(); keep("launch",o); sideRefresh(); }).catch(function(){});
}
$("#guideclose").addEventListener("click", function(){ $("#guide").close(); });
/* a download in progress as a row of the Models or Datasets table, laid out like the rows under it */
function dlRows(what){
  return TASKS.filter(function(t){ return t.kind==="download"&&t.what===what&&live(t); }).map(function(t){
    var pr=t.total?Math.min(100,Math.round(100*(t.done||0)/t.total)):null, tg=t.target||"", repo=String(t.repo||"");
    var prog='<span class="dlcell"><span class="dlspin" aria-hidden="true"></span><span class="dlbar"><i style="width:'+(pr==null?4:pr)+'%"></i></span><span class="dlpct">'+(pr==null?"…":pr+"%")+'</span></span>';
    var size=t.total?formatBytes(Math.min(t.done||0,t.total))+" of "+formatBytes(t.total):"";
    var cancel='<td><div class="runact"><button class="btn small" data-dl-cancel="'+esc(t.id)+'" type="button">Cancel</button></div></td>';
    if(what==="model") return '<tr class="dlrowt" title="'+esc(t.message||"Downloading")+'"><td><b>'+esc(repo.split("/").pop())+'</b></td><td class="muted ell" title="'+esc(repo)+'">Hugging Face · '+esc(repo)+'</td>'+
      '<td class="mono muted ell" title="'+esc(tg)+'">'+esc(tg.split("/").slice(-2).join("/"))+'</td><td class="num muted" title="'+esc(size)+'">'+(t.total?formatBytes(t.total):"")+'</td><td style="padding-left:24px" title="'+esc(size)+'">'+prog.replace('class="dlbar"','class="dlbar sm"')+'</td>'+cancel+'</tr>';
    return '<tr class="dlrowt" title="'+esc(t.message||"Downloading")+'"><td><b>'+esc(repo.split("/").pop())+'</b></td><td class="muted">Downloading</td><td>'+prog+(size?' <span class="muted" style="margin-left:8px">'+size+'</span>':'')+'</td>'+
      '<td class="muted">Hugging Face '+esc(repo)+'</td>'+cancel+'</tr>';
  }).join("");
}
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-dl-cancel]"); if(!b||b.closest("#dlbody")) return;
  b.disabled=true; postLaunch({kind:"download",action:"cancel",id:b.getAttribute("data-dl-cancel")}).then(function(){ watchTask(); });
});
/* ---- pages of 25 rows under the Datasets, Models and Training tables, like the Jobs list ---- */
var PG={}, PGS=25, PG_SIZES=[5,10,25,50,100], PG_DEF={hr:5,ha:5}, PG_FIX={ev:10,ej:5,dep:5,ready:10,ap:10,ag:5};
var PG_AUTO={};   /* rows that fit the screen, per list, until the user picks a size */
function pgChosen(k){ var n=0; try{ n=+localStorage.getItem("exa-pgs2-"+k)||0; }catch(e){} return PG_SIZES.indexOf(n)>=0?n:0; }
function pgSize(k){ return PG_DEF[k]||pgChosen(k)||PG_FIX[k]||PG_AUTO[k]||PGS; }   /* Home cards: always 5, no picker */
function pgFit(){ clearTimeout(pgFit.t); pgFit.t=setTimeout(pgFitNow,40); }
function pgFitNow(){
  var c=$("#content"), inner=c&&c.querySelector(".inner"); if(!inner||!c.clientHeight) return;
  if((pgFitNow.n=(pgFitNow.n||0)+1)>6) return;   /* never loop: a few passes settle it */
  clearTimeout(pgFitNow.r); pgFitNow.r=setTimeout(function(){ pgFitNow.n=0; },800);
  var free=c.clientHeight-inner.offsetHeight, MIN=3, todo=[];
  Object.keys(PG_DRAW).concat("j").forEach(function(k){
    if(PG_DEF[k]||PG_FIX[k]||pgChosen(k)) return;
    var el=k==="j"?$("#pgz"):document.getElementById("pg-"+k); if(!el) return; var box=k==="j"?$("#rows"):el.parentNode; if(!box||!box.offsetParent) return;
    var tb=k==="j"?$("#rows"):box.querySelector("tbody"); if(!tb) return;
    var rows=tb.querySelectorAll("tr[data-id],tr[data-side],tr:not(:only-child)"), cur=rows.length; if(!cur) return;
    var h=rows[0].getBoundingClientRect().height; if(!h) return;
    todo.push({k:k,cur:cur,h:h});
  });
  todo.sort(function(a,b){ return b.cur-a.cur; });
  todo.forEach(function(t){ var n=t.cur, z=pgSize(t.k);
    if(free<0){ n=Math.max(MIN,t.cur-Math.ceil(-free/t.h)); free+=(t.cur-n)*t.h; }
    else if(free>=t.h&&t.cur===z){ var add=Math.floor(free/t.h); n=Math.min(100,t.cur+add); free-=add*t.h; }
    if(n!==z){ PG_AUTO[t.k]=n; if(t.k==="j") drawJobs(false); else PG_DRAW[t.k](); }
  });
}
window.addEventListener("resize",function(){ pgFitNow.n=0; pgFit(); });
if(window.ResizeObserver) window.addEventListener("DOMContentLoaded",function(){ var i=document.querySelector("#content .inner"); if(i) new ResizeObserver(function(){ pgFit(); }).observe(i); });   /* a banner sliding in changes the room left: count again */
window.addEventListener("xroute",function(){ pgFitNow.n=0; setTimeout(pgFit,60); });
function pgSel(k){ var z=pgSize(k); return '<label class="pgz">'+(PG_DEF[k]?'<span class="vh">Items per page</span>':'Items per page')+'<select data-pgs="'+k+'" aria-label="Items per page">'+(PG_SIZES.indexOf(z)<0?PG_SIZES.concat(z).sort(function(a,b){return a-b}):PG_SIZES).map(function(n){ return '<option'+(n===z?" selected":"")+'>'+n+'</option>'; }).join("")+'</select></label>'; }
document.addEventListener("change",function(e){ var k=e.target.getAttribute&&e.target.getAttribute("data-pgs"); if(!k) return; try{ localStorage.setItem("exa-pgs2-"+k,e.target.value); }catch(x){} if(k==="j"){ JS.page=0; drawJobs(true); } else { PG[k]=0; PG_DRAW[k](); } });
var PG_DRAW={ap:function(){ renderAccess(); },ag:function(){ renderAccess(); },ej:function(){ renderEvJobs(); },dep:function(){ renderDeploy(); },ready:function(){ renderDeploy(); },hr:function(){ renderMenus(); },ha:function(){ renderMenus(); },d:function(){ renderData(); },mt:function(){ renderModels(); },mf:function(){ renderModels(); },r:function(){ renderRuns(); },ev:function(){ renderCompare(); }};
/* ---- the same pieces on every list: sortable headers, row icons with a menu, the Job ID cell ---- */
var SORTS={}, SORTF={
  ap:{name:function(p){ return p.name.toLowerCase(); },n:function(p){ return p.today.requests||0; },size:function(p){ return p.today.tokens||0; }},
  r:{status:function(x){return x.status},name:function(x){return String(x.name||"").toLowerCase()},started:function(x){return x.started},secs:function(x){return x.duration_s},loss:function(x){return x.eval_loss},kwh:function(x){return x.energy_kwh}},
  ev:{name:function(x){return String(x.name||"").toLowerCase()},n:function(x){return evStats(x).n},avg:function(x){return evStats(x).avg},started:function(x){return x.started}},
  ej:{st:function(x){return x.st},name:function(x){return String(x.name||"").toLowerCase()},kind:function(x){return x.kind},id:function(x){return Number(x.id)}},
  dep:{st:function(x){return x.st},name:function(x){ var sv=(x.j&&x.j.serve)||{}; return String(sv.model||(x.run&&x.run.name)||x.name||"").split("/").pop().toLowerCase(); },secs:function(x){return x.secs},id:function(x){return x.id}},
  ready:{name:function(x){return String(x.name||"").toLowerCase()},t:function(x){return x.t}},
  mt:{name:function(x){return String(x.name||"").toLowerCase()},type:function(x){return x.type},size:function(x){return x.size},t:function(x){return x.t},loss:function(x){return x.loss}},
  d:{name:function(x){return String(x.d&&x.d.name||"").toLowerCase()}}};
function sortList(k,list){ var s=SORTS[k], f=s&&SORTF[k]&&SORTF[k][s.col]; if(!f) return list;
  return list.map(function(x,i){return [x,i]}).sort(function(a,b){ var va=f(a[0]), vb=f(b[0]), na=va==null||va===""||(typeof va==="number"&&isNaN(va)), nb=vb==null||vb===""||(typeof vb==="number"&&isNaN(vb));
    if(na||nb) return na&&nb?a[1]-b[1]:na?1:-1; var c=va<vb?-1:va>vb?1:0; return c?c*s.dir:a[1]-b[1]; }).map(function(p){return p[0]}); }
function sth(k,col,label,cls,title){ var s=SORTS[k], on=s&&s.col===col, ar='<svg class="ic sa"><use href="#i-sort"/></svg>', num=/num/.test(cls||"");
  return '<th class="sortable'+(cls?" "+cls:"")+'" data-sk="'+k+':'+col+'"'+(on?' aria-sort="'+(s.dir>0?"ascending":"descending")+'"':'')+(title?' title="'+esc(title)+'"':'')+'>'+(num?ar+label:label+ar)+'</th>'; }
function markSorts(){ document.querySelectorAll("th[data-sk]").forEach(function(th){ var a=th.getAttribute("data-sk").split(":"), s=SORTS[a[0]];
  if(s&&s.col===a[1]) th.setAttribute("aria-sort",s.dir>0?"ascending":"descending"); else th.removeAttribute("aria-sort"); }); }
document.addEventListener("click",function(e){ var th=e.target.closest&&e.target.closest("th[data-sk]"); if(!th) return; var a=th.getAttribute("data-sk").split(":"), s=SORTS[a[0]];
  var num=/^(started|t|secs|size|loss|kwh|n|avg|id)$/.test(a[1]);
  SORTS[a[0]]=s&&s.col===a[1]?{col:a[1],dir:-s.dir}:{col:a[1],dir:num?-1:1}; PG[a[0]]=0; (PG_DRAW[a[0]]||function(){})(); markSorts(); });
function riaBtn(icon,label,attrs,cls){ return '<button type="button" class="ria'+(cls?" "+cls:"")+'" '+attrs+' aria-label="'+esc(label)+'" title="'+esc(label)+'">'+ic(icon)+'</button>'; }
function rowActs(icons,key,more){ return '<div class="runact">'+icons.join("")+(more&&more.length?rowMenu(key,more):'')+'</div>'; }
function jidCell(id){ return '<td class="jidc">'+esc(id)+'<button type="button" class="jdel jcp" data-jcp="'+esc(id)+'" aria-label="Copy job ID '+esc(id)+'" title="Copy job ID">'+ic("copy")+'</button></td>'; }
document.addEventListener("click",function(e){ var t=e.target; if(!t.closest) return; var b;
  if((b=t.closest("[data-jcp]"))&&!b.closest("#rows")){ e.stopPropagation(); var jid=b.getAttribute("data-jcp"); (navigator.clipboard?navigator.clipboard.writeText(jid):Promise.reject()).then(function(){ copiedTick(b,"Job ID copied"); }).catch(function(){ window.prompt("Copy this:",jid); }); return; }
  if((b=t.closest("[data-ropen]"))){ var tr=b.closest("tr[data-side]"); if(tr) sideOpenKey(tr.getAttribute("data-side")); return; }
  if((b=t.closest("[data-dep-path]"))&&!b.closest("#readyrows")){ e.stopPropagation(); launchForm.hours=""; launchForm.pick="m:"+b.getAttribute("data-dep-path"); launchForm.run=null; openStart("serve"); return; }
  if((b=t.closest("[data-open=serve]"))&&!b.closest("#readyrows")){ e.stopPropagation(); launchForm.hours=""; openStart("serve",b.getAttribute("data-run")); return; }
},true);
function pageOf(k,list){
  list=sortList(k,list); setTimeout(markSorts,0);
  var z=pgSize(k), pages=Math.max(1,Math.ceil(list.length/z)); if((PG[k]||0)>=pages) PG[k]=pages-1; var p=PG[k]||0, from=p*z, part=list.slice(from,from+z);
  var el=document.getElementById("pg-"+k);
  if(el&&PG_DEF[k]) el.innerHTML=list.length?'<div class="pg pgs"><span class="grow">'+(from+1)+'–'+(from+part.length)+' of '+list.length+'</span>'+
    '<button type="button" data-pg="'+k+':-1"'+(p===0?" disabled":"")+' aria-label="Previous page"><svg class="ic"><use href="#i-chevl"/></svg></button><button type="button" data-pg="'+k+':1"'+(p>=pages-1?" disabled":"")+' aria-label="Next page"><svg class="ic"><use href="#i-chevr"/></svg></button></div>':'';   /* Home cards: a compact pager */
  else if(el) el.innerHTML=list.length&&pages>1?'<div class="pg">'+pgSel(k)+'<span class="grow">'+(from+1)+'–'+(from+part.length)+' of '+list.length+(list.length===1?" item":" items")+'</span><span>'+(p+1)+' of '+pages+(pages===1?" page":" pages")+'</span>'+
    '<button type="button" data-pg="'+k+':-1"'+(p===0?" disabled":"")+' aria-label="Previous page"><svg class="ic"><use href="#i-chevl"/></svg></button><button type="button" data-pg="'+k+':1"'+(p>=pages-1?" disabled":"")+' aria-label="Next page"><svg class="ic"><use href="#i-chevr"/></svg></button></div>':'';
  if(!PG_DEF[k]) pgFit();
  return part;
}
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("[data-pg]"); if(!b||b.disabled) return; var a=b.getAttribute("data-pg").split(":"); PG[a[0]]=Math.max(0,(PG[a[0]]||0)+Number(a[1])); PG_DRAW[a[0]](); });
/* ---- filters of the Models and Datasets pages: text, a tab and sources, like the Jobs list ---- */
var RF={m:{q:"",tab:"all",src:[]},d:{q:"",tab:"all",src:[]}};
var RF_TABS={m:[["all","All"],["finetuned","Fine-tuned"],["full","Full models"],["downloaded","Downloaded"],["added","Added"]],d:[["all","All"],["tokenized","Tokenised"],["raw","Raw"]]};
var RF_SRC={m:[["trained","Trained"],["huggingface","Hugging Face"],["merged","Full model"],["folder","Added folder"],["upload","Uploaded"]],d:[["huggingface","Hugging Face"],["upload","Uploaded"],["folder","Folder"],["cleaned","Cleaned"]]};
function rfHit(k,text,tab,src){ var f=RF[k]; return (f.tab==="all"||f.tab===tab)&&(!f.src.length||f.src.indexOf(src)>=0)&&(!f.q||String(text).toLowerCase().indexOf(f.q.toLowerCase())>=0); }
function rfTabs(k,counts){
  var f=RF[k]; $("#"+k+"tabs").innerHTML=RF_TABS[k].map(function(t){ return '<button role="tab" data-ft="'+k+':'+t[0]+'" aria-selected="'+(f.tab===t[0])+'" class="'+(f.tab===t[0]?"on":"")+'">'+t[1]+'<span class="n">'+(counts[t[0]]||0)+'</span></button>'; }).join("");
  $("#"+k+"src-l").textContent=f.src.length?f.src.length+(f.src.length>1?" sources":" source"):"All sources";
}
function rfPop(k){ var f=RF[k]; return '<div class="pmh">Show these sources</div>'+RF_SRC[k].map(function(o){ return '<label><input type="checkbox" data-fs="'+k+':'+o[0]+'"'+(f.src.indexOf(o[0])>=0?" checked":"")+'>'+esc(o[1])+'</label>'; }).join("")+'<hr><button type="button" data-fsclear="'+k+'">Show all sources</button>'; }
function rfDraw(k){ if(k==="m"){ PG.mt=0; renderModels(); } else { PG.d=0; renderData(); } }
document.addEventListener("input",function(e){ var k=e.target.getAttribute&&e.target.getAttribute("data-fq"); if(k){ RF[k].q=e.target.value; rfDraw(k); } });
document.addEventListener("click",function(e){
  var t=e.target, b;
  if((b=t.closest&&t.closest("[data-ft]"))){ var a=b.getAttribute("data-ft").split(":"); RF[a[0]].tab=a[1]; rfDraw(a[0]); return; }
  if((b=t.closest&&t.closest("[data-fsrc]"))){ popFor===b?closePop():openPop(b,rfPop(b.getAttribute("data-fsrc"))); return; }
  if((b=t.closest&&t.closest("[data-fsclear]"))){ var k=b.getAttribute("data-fsclear"); RF[k].src=[]; rfDraw(k); closePop(); return; }
});
document.addEventListener("change",function(e){ var v=e.target.getAttribute&&e.target.getAttribute("data-fs"); if(!v) return; var a=v.split(":"), l=RF[a[0]].src, i=l.indexOf(a[1]);
  if(e.target.checked&&i<0) l.push(a[1]); if(!e.target.checked&&i>=0) l.splice(i,1); rfDraw(a[0]); });
var MKIND={merged:["full","Full model"],huggingface:["downloaded","Downloaded"],folder:["added","Added folder"],upload:["added","Uploaded"]};
function mkind(m){ return MKIND[m.source]||["added","Added folder"]; }
function noteIc(n){ return n?' <span class="noteic" title="'+esc(n)+'"><svg viewBox="0 0 24 24"><path d="M5 6h14M5 11h14M5 16h9"/></svg></span>':''; }
function modelDetails(path){
  var m=((pathOpts&&pathOpts.model_dirs)||[]).filter(function(x){ return x.path===path; })[0];
  var from=!m?"":m.source==="merged"?"Full model"+(m.base?" · from "+m.base:""):m.source==="folder"?"Added folder":m.source==="upload"?"Uploaded":"Hugging Face · "+(m.repo||"");
  var acts=[xb("",'data-md="edit" data-p="'+esc(path)+'"',"Edit"),xb("x2",'data-md="remove" data-p="'+esc(path)+'"',"Remove")].concat(m&&m.deletable?[xb("danger",'data-md="delete" data-p="'+esc(path)+'"',"Delete files")]:[]);
  var o={key:"mdir|"+path,sub:"Model folder"+(from?" · "+from:""),title:m?m.name:path.split("/").pop(),note:m&&m.note,actions:acts};
  sideOpen(Object.assign({html:'<div class="muted">Reading the folder…</div>'},o));
  var mine=function(){ return RS&&RS.key===o.key; };
  postLaunch({kind:"modeldir",action:"details",path:path}).then(function(r){
    if(!mine()) return; var d=r.j||{}; if(!d.ok){ $("#rpbody").innerHTML='<div class="note-card">'+esc(d.error||"Could not read the folder.")+'</div>'; return; }
    var num=function(x){ return x==null||x===""?null:Number(x).toLocaleString(); };
    var rows=[["Architecture",esc(d.architecture||"–")],["Kind",d.multimodal?"multimodal (images, video or audio with text)":"language model"],
      ["Parameters",d.params_b!=null?"about "+d.params_b+" billion":null],["Precision",esc(d.dtype||"")],["Context length",num(d.context)?num(d.context)+" tokens":null],
      ["Layers",num(d.layers)],["Hidden size",num(d.hidden)],["Experts",num(d.experts)],["Vocabulary",num(d.vocab)?num(d.vocab)+" tokens":null],
      ["Licence",esc(d.license||"")],["Files",d.files+" ("+d.weight_files+" weight file"+(d.weight_files===1?"":"s")+"), "+formatBytes(d.bytes)],
      ["Folder",'<span class="mono" style="word-break:break-all">'+esc(d.path)+'</span>']];
    var h=analysisCard("What it holds",'<table>'+rows.filter(function(x){ return x[1]; }).map(function(x){ return kv(x[0],x[1]); }).join("")+'</table>');
    if(d.merged) h+=analysisCard("Saved as full model",'<table>'+kv("Base model",'<span class="mono" style="word-break:break-all">'+esc(d.merged.base)+'</span>')+kv("Adapter",'<span class="mono" style="word-break:break-all">'+esc(d.merged.adapter)+'</span>')+(d.merged.rank?kv("LoRA rank",esc(d.merged.rank)+(d.merged.alpha?" (alpha "+esc(d.merged.alpha)+")":"")):"")+'</table>');
    $("#rpbody").innerHTML=h;
  }).catch(function(){ if(mine()) $("#rpbody").innerHTML='<div class="note-card">The page could not reach the hub.</div>'; });
}
/* ---- uploads from this computer: files go up in pieces, each written to disk on the cluster as it arrives.
   A piece that fails is sent again from where the file on the cluster ends, so a lost connection costs one piece, not the upload. ---- */
var UP=null, UP_BIG=10*2**30, UP_PART=/^[A-Za-z0-9][A-Za-z0-9 _.+()=,@-]{0,199}$/;
function upName(t){ return String(t||"").replace(/\.[A-Za-z0-9]+$/,"").replace(/[^A-Za-z0-9_.-]+/g,"-").replace(/^[^A-Za-z0-9]+/,"").slice(0,64)||"upload"; }
function upPick(kind,list){
  var files=[], skipped=[], bad=[];
  Array.prototype.forEach.call(list||[],function(f){
    var rel=f._rel||(f.webkitRelativePath&&f.webkitRelativePath.indexOf("/")>0?f.webkitRelativePath.split("/").slice(1).join("/"):f.name);
    var parts=rel.split("/");
    if(parts.some(function(p){ return p.charAt(0)==="."; })){ skipped.push(rel); return; }          // .cache, .gitattributes and other hidden files stay behind
    if(parts.some(function(p){ return !UP_PART.test(p); })){ bad.push(rel); return; }
    files.push({f:f,path:rel,size:f.size});
  });
  var root=list&&list.root?list.root:list&&list[0]&&list[0].webkitRelativePath?list[0].webkitRelativePath.split("/")[0]:(files[0]?files[0].path.split("/").pop().replace(/\.[^.]*$/,""):"");
  return {files:files,skipped:skipped,bad:bad,root:root,total:files.reduce(function(a,x){return a+x.size},0)};
}
function openUpload(kind){
  if(UP&&!UP.over){ toast("An upload is already running. Wait for it to finish or cancel it."); return; }
  var model=kind==="model";
  openAna(model?"Upload a model folder":"Upload a dataset",
    (model?'<div class="srow"><label class="lbl req" for="up-files">Model</label><div class="updrop" id="up-drop" role="button" tabindex="0">Drop the model folder here, <b>choose the folder</b> or <a href="#" id="up-pickfiles">choose the files</a></div>'+
      '<input id="up-files" type="file" hidden webkitdirectory directory><input id="up-mfiles" type="file" hidden multiple accept=".json,.safetensors,.bin,.model,.txt,.jinja,.py,.tiktoken">'+
      '<div class="sub">A Hugging Face model folder: config.json, the .safetensors (or .bin) weight files, and the tokenizer files. A folder dialog shows folders only, so to see the .safetensors files use choose the files and select them all. Hidden files such as .cache stay behind.</div><div class="upsum" id="up-sum"></div><div id="up-check"></div></div>'
    :'<div class="srow"><label class="lbl">What you have</label><div class="chips" id="up-mode">'+chip("One set of files",true,'data-upmode="one"')+chip("Separate train, validation and test",false,'data-upmode="parts"')+'</div>'+
      '<div class="sub">Row files (JSONL, JSON, CSV, Parquet) or pictures in one folder per class, such as EuroSAT/AnnualCrop/*.jpg. Thousands of pictures go quickest as one .zip or .tar file, unpacked on the cluster. One set: files or folders named train, validation (or val, dev) and test are kept apart as they are, and the rest can be split for you. Separate: put each part in its own box.</div></div>'+
      '<div id="up-zones"></div>'+
      '<div class="srow" id="up-hold"><label><input id="up-holdon" type="checkbox"> Hold out a validation and a test part</label>'+
      '<div class="chips" id="up-holdpct" style="display:none;margin-top:8px"><input id="up-hval" type="number" min="0" max="49" step="0.5" value="2" style="width:80px"><span class="muted">% validation</span>'+
      '<input id="up-htest" type="number" min="0" max="49" step="0.5" value="2" style="width:80px;margin-left:12px"><span class="muted">% test</span></div>'+
      '<div class="sub">Only the parts the files do not have already are made, from the training rows, the same way every time. Works on row files and on pictures in class folders, split class by class; pictures are listed, not copied.</div></div>')+
    '<div class="srow"><label class="lbl req" for="up-name">Name</label><input id="up-name" type="text" maxlength="64" spellcheck="false" autocomplete="off"><div class="sub">'+(model?"The folder is saved as models/&lt;name&gt; in your run folder.":"Saved as data/&lt;name&gt; in your run folder and kept as version 1 of this dataset.")+' Letters, digits, _ - and .</div></div>'+
    '<div class="srow"><label class="lbl" for="up-note">Note (optional)</label><textarea id="up-note" rows="2" maxlength="2000" style="width:100%"></textarea></div>'+
    '<div id="up-big"></div><div id="up-msg" class="sub" style="color:var(--bad)"></div>'+
    '<div style="display:flex;gap:8px;justify-content:flex-end;margin-top:12px"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn primary" type="button" id="up-go" disabled>Upload</button></div>');
  $("#anabody").setAttribute("data-up",kind); UPS={mode:"one",p:{}}; if(!model) upZones(); upShowPick(null); tipify($("#anabody"));
}
var UPS={mode:"one",p:{}}, UP_ZONES={one:[["all","Files",true]],parts:[["train","Training",true],["val","Validation",false],["test","Test",false]]};
function upZones(){
  $("#up-zones").innerHTML=UP_ZONES[UPS.mode].map(function(z){
    var p=UPS.p[z[0]];
    return '<div class="srow"><label class="lbl'+(z[2]?' req':'')+'">'+z[1]+(z[2]?'':' <span class="muted">(optional)</span>')+'</label><div class="updrop" data-upz="'+z[0]+'" role="button" tabindex="0">'+
      (p?'<b>'+p.files.length+(p.files.length===1?" file":" files")+'</b> · '+formatBytes(p.total)+' · <a href="#" data-upclr="'+z[0]+'">clear</a>':'Drop files here, <b>choose files</b> or <a href="#" data-updir="'+z[0]+'">a folder</a>')+'</div>'+
      '<input type="file" hidden multiple data-upin="'+z[0]+'"><input type="file" hidden webkitdirectory directory data-upindir="'+z[0]+'"></div>';
  }).join("");
  $("#up-hold").style.display=UPS.mode==="parts"&&UPS.p.val&&UPS.p.test?"none":"";
}
function upMerged(){
  if(UPS.mode==="one") return UPS.p.all||null;
  if(!UPS.p.train) return null;
  var out={files:[],skipped:[],bad:[],root:UPS.p.train.root,total:0}, dir={train:"train/",val:"validation/",test:"test/"};
  ["train","val","test"].forEach(function(k){ var p=UPS.p[k]; if(!p) return;
    p.files.forEach(function(x){ out.files.push({f:x.f,path:dir[k]+x.path,size:x.size}); }); out.skipped=out.skipped.concat(p.skipped); out.bad=out.bad.concat(p.bad); out.total+=p.total; });
  return out;
}
function modelProblem(names){               /* the same checks as the cluster's (uploads.model_files_problem) */
  var top=names.filter(function(n){ return n.indexOf("/")<0; }), low=top.map(function(n){ return n.toLowerCase(); });
  var w=top.filter(function(n){ var l=n.toLowerCase(); return /\.(safetensors|bin)$/.test(l)&&l!=="training_args.bin"; });
  if(low.indexOf("adapter_config.json")>=0&&low.indexOf("config.json")<0) return "This is a LoRA adapter (adapter_config.json), not a full model. Merge it into its base model first (Models, More, Save as full model), or upload the base model folder.";
  if(low.indexOf("config.json")<0) return low.some(function(n){ return /\.gguf$/.test(n); })?"GGUF files are for llama.cpp. ExaAI needs the Hugging Face folder with config.json and .safetensors files.":"config.json is missing. Choose the folder that holds it, or select config.json together with the weight files.";
  if(!w.length) return "No weight files. Select the .safetensors (or .bin) files together with config.json.";
  var sh={};
  w.forEach(function(n){ var m=n.match(/^(.*)-(\d{5})-of-(\d{5})\.(safetensors|bin)$/); if(m){ var k=m[1]+"|"+m[3]+"|"+m[4]; (sh[k]=sh[k]||{})[+m[2]]=1; } });
  for(var k in sh){ var p=k.split("|"), t=+p[1], miss=[]; for(var i=1;i<=t;i++) if(!sh[k][i]) miss.push(i);
    if(miss.length) return miss.length+" of "+t+" weight files are missing, for example "+p[0]+"-"+String(miss[0]).padStart(5,"0")+"-of-"+p[1]+"."+p[2]+". Select every part."; }
  return "";
}
function modelCheck(pick){
  var names=pick.files.map(function(x){ return x.path; }), top=names.filter(function(n){ return n.indexOf("/")<0; }).map(function(n){ return n.toLowerCase(); });
  var w=pick.files.filter(function(x){ return x.path.indexOf("/")<0&&/\.(safetensors|bin)$/i.test(x.path)&&x.path.toLowerCase()!=="training_args.bin"; });
  var tok=top.some(function(n){ return /^(tokenizer\.json|tokenizer\.model|vocab\.json|tokenizer_config\.json)$/.test(n); });
  var row=function(ok,t){ return '<li class="'+(ok===true?"ok":ok===false?"no":"warn")+'">'+(ok===true?ic("check"):ok===false?ic("close"):ic("help"))+'<span>'+t+'</span></li>'; };
  return {why:modelProblem(names),html:'<ul class="upchk">'+row(top.indexOf("config.json")>=0,"config.json")+
    row(w.length>0,w.length?w.length+" weight file"+(w.length===1?"":"s")+" · "+formatBytes(w.reduce(function(a,x){ return a+x.size; },0))+" · "+esc(w.slice(0,2).map(function(x){ return x.path; }).join(", "))+(w.length>2?" …":""):"weight files (.safetensors or .bin)")+
    row(tok?true:"warn",tok?"tokenizer files":"no tokenizer files: chat and training need them, add tokenizer.json and tokenizer_config.json")+'</ul>'};
}
function upShowPick(pick){
  var kind=$("#anabody").getAttribute("data-up"); upShowPick.p=pick;
  var mc=kind==="model"&&pick&&pick.files.length?modelCheck(pick):null;
  if($("#up-check")) $("#up-check").innerHTML=mc?mc.html+(mc.why?'<div class="upwhy">'+esc(mc.why)+'</div>':''):"";
  if($("#up-sum")) $("#up-sum").textContent=pick?pick.files.length+(pick.files.length===1?" file":" files")+" · "+formatBytes(pick.total)+(pick.skipped.length?" · "+pick.skipped.length+" hidden left out":""):"";
  $("#up-msg").textContent=pick&&pick.bad.length?pick.bad.length+" file(s) have names that cannot be used, for example "+pick.bad[0]+". Rename them with letters, digits, spaces and _ . - + ( ) = , @":"";
  if(pick&&!$("#up-name").value) $("#up-name").value=upName(pick.root);
  var wd=(state&&state.workdir)||"<run folder>", big=pick&&pick.total>UP_BIG;
  $("#up-big").innerHTML=big?'<div class="upbig">This is '+formatBytes(pick.total)+'. Through the browser that can take hours. rsync from a terminal on this computer is faster and goes on after a break:<code>rsync -avP --partial '+esc(pick.root||"FOLDER")+'/ '+esc((state&&state.user)||"you")+'@&lt;login node&gt;:'+esc(wd.replace(/\/+$/,"")+(kind==="model"?"/models/":"/data/")+($("#up-name").value||upName(pick.root)))+'/</code>Then use <b>Add a folder</b> to put it on this page. You can still upload here if you prefer.</div>':"";
  $("#up-go").disabled=!(pick&&pick.files.length&&!pick.bad.length&&!(mc&&mc.why));
}
document.addEventListener("click",function(e){
  if(e.target&&e.target.id==="up-pickfiles"){ e.preventDefault(); e.stopPropagation(); $("#up-mfiles").click(); return; }
  if(e.target&&e.target.closest&&e.target.closest("#up-drop")) $("#up-files").click(); });
document.addEventListener("change",function(e){ if(e.target&&e.target.id==="up-mfiles") upShowPick(upPick("model",e.target.files)); });
function upDropped(dt){                                 /* the files of a drop, with the paths inside a dropped folder */
  var items=dt&&dt.items?Array.prototype.slice.call(dt.items):[], entries=items.map(function(i){ return i.webkitGetAsEntry&&i.webkitGetAsEntry(); }).filter(Boolean);
  if(!entries.length) return Promise.resolve(Array.prototype.slice.call((dt&&dt.files)||[]));
  var one=entries.length===1&&entries[0].isDirectory, out=[];
  function walk(en){
    if(en.isFile) return new Promise(function(ok){ en.file(function(f){ var p=en.fullPath.replace(/^\//,""); f._rel=one?p.split("/").slice(1).join("/"):p; out.push(f); ok(); },function(){ ok(); }); });
    var rd=en.createReader(), all=[];
    return new Promise(function(ok){ (function more(){ rd.readEntries(function(es){ if(!es.length) return Promise.all(all.map(walk)).then(function(){ ok(); }); all=all.concat(Array.prototype.slice.call(es)); more(); },function(){ ok(); }); })(); });
  }
  return Promise.all(entries.map(walk)).then(function(){ if(one) out.root=entries[0].name; return out; });
}
document.addEventListener("click",function(e){
  var t=e.target; if(!t||!t.closest||!$("#up-zones")||!t.closest("#anabody")) return;
  var m=t.closest("[data-upmode]"); if(m){ UPS.mode=m.getAttribute("data-upmode"); UPS.p={}; $("#up-mode").querySelectorAll("[data-upmode]").forEach(function(c){ c.classList.toggle("on",c===m); c.setAttribute("aria-pressed",c===m?"true":"false"); }); upZones(); upShowPick(null); return; }
  var c=t.closest("[data-upclr]"); if(c){ e.preventDefault(); e.stopPropagation(); delete UPS.p[c.getAttribute("data-upclr")]; upZones(); upShowPick(upMerged()); return; }
  var d=t.closest("[data-updir]"); if(d){ e.preventDefault(); e.stopPropagation(); $('[data-upindir="'+d.getAttribute("data-updir")+'"]').click(); return; }
  var z=t.closest("[data-upz]"); if(z) $('[data-upin="'+z.getAttribute("data-upz")+'"]').click();
  if(t.id==="up-holdon") $("#up-holdpct").style.display=t.checked?"":"none";
});
document.addEventListener("change",function(e){
  var t=e.target, k=t&&t.getAttribute&&(t.getAttribute("data-upin")||t.getAttribute("data-upindir")); if(!k) return;
  if(t.files&&t.files.length){ UPS.p[k]=upPick("data",t.files); } upZones(); upShowPick(upMerged());
});
document.addEventListener("keydown",function(e){ if(e.target&&e.target.id==="up-drop"&&(e.key==="Enter"||e.key===" ")){ e.preventDefault(); $("#up-files").click(); } });
document.addEventListener("change",function(e){ if(e.target&&e.target.id==="up-files") upShowPick(upPick($("#anabody").getAttribute("data-up"),e.target.files)); });
document.addEventListener("input",function(e){ if(e.target&&e.target.id==="up-name"&&upShowPick.p) upShowPick(upShowPick.p); });
["dragover","dragleave","drop"].forEach(function(ev){ document.addEventListener(ev,function(e){
  var z=e.target&&e.target.closest&&e.target.closest("#up-drop,[data-upz]"); if(!z) return; e.preventDefault();
  if(z.hasAttribute("data-upz")){ z.classList.toggle("over",ev==="dragover"); if(ev==="drop"&&e.dataTransfer){ var zk=z.getAttribute("data-upz"); upDropped(e.dataTransfer).then(function(fs){ UPS.p[zk]=upPick("data",fs); upZones(); upShowPick(upMerged()); }); } return; }
  z.classList.toggle("over",ev==="dragover");
  if(ev==="drop"&&e.dataTransfer){ var kd=$("#anabody").getAttribute("data-up"); upDropped(e.dataTransfer).then(function(fs){ upShowPick(upPick(kd,fs)); }); }
}); });
document.addEventListener("click",function(e){
  if(!e.target||e.target.id!=="up-go") return;
  var kind=$("#anabody").getAttribute("data-up"), pick=upShowPick.p, name=$("#up-name").value.trim(), note=$("#up-note").value;
  var hold=kind==="data"&&$("#up-holdon")&&$("#up-holdon").checked&&$("#up-hold").style.display!=="none"?{hold_val:$("#up-hval").value,hold_test:$("#up-htest").value}:null;
  if(!pick||!pick.files.length) return;
  e.target.disabled=true; $("#up-msg").textContent="";
  postLaunch({kind:"upload",action:"begin",what:kind,name:name,note:note,files:pick.files.map(function(x){ return {path:x.path,size:x.size}; })}).then(function(r){
    if(!(r.j&&r.j.ok)){ $("#up-msg").textContent=(r.j&&r.j.error)||"The upload could not start."; e.target.disabled=false; return; }
    $("#anabox").close();
    UP={id:r.j.id,kind:kind,name:name,hold:hold,files:pick.files,i:0,off:0,total:pick.total,sent:0,chunk:Math.min(8*2**20,r.j.chunk||8*2**20),tries:0,t0:Date.now(),over:false,err:"",ctl:null};
    upTray(); upNext();
  }).catch(function(){ $("#up-msg").textContent="The page could not reach the hub."; e.target.disabled=false; });
});
function ownTestPicks(){                       /* datasets with a test part: one click fills in the test data */
  var ds=((pathOpts&&pathOpts.datasets)||[]).map(function(d){ return {name:d.name,v:d.versions[0]}; }).filter(function(x){ return x.v&&x.v.parts&&x.v.parts.test; });
  if(!ds.length) return '<div class="sub" style="margin-top:6px">No dataset has a test part yet: split one under Datasets, More, Split data, or give a test file below.</div>';
  return '<div class="chips" style="margin-top:8px">'+ds.map(function(x){ var p=x.v.parts.test; return chip(x.name+" v"+x.v.version+" · test",launchForm.own.data===p,'data-owntest="'+esc(p)+'" data-ownname="'+esc((x.name+"_test").replace(/[^A-Za-z0-9_]+/g,"_").replace(/^[^A-Za-z]+/,"t_").slice(0,60))+'"'); }).join("")+'</div>';
}
function partsLine(p){ if(!p) return ""; var n={train:"train",val:"validation",test:"test"}, R=p.rows||{}, rk={train:"train",val:"validation",test:"test"};
  return ["train","val","test"].filter(function(k){ return p[k]; }).map(function(k){ return n[k]+(R[rk[k]]!=null?" "+Number(R[rk[k]]).toLocaleString():""); }).join(" / "); }
function partsText(p){ var n={train:"training",val:"validation",test:"test"}, k=["train","val","test"].filter(function(x){ return p&&p[x]; }); return k.map(function(x){ return n[x]; }).join(", ")+" parts"; }
function upDoneBytes(){ var n=0; for(var k=0;k<UP.i;k++) n+=UP.files[k].size; return n+UP.off; }
function upNext(){
  if(!UP||UP.over) return;
  while(UP.i<UP.files.length&&UP.off>=UP.files[UP.i].size){ UP.i++; UP.off=0; }
  if(UP.i>=UP.files.length) return upFinish();
  var f=UP.files[UP.i], end=Math.min(f.size,UP.off+UP.chunk), part=f.f.slice(UP.off,end);
  UP.ctl=window.AbortController?new AbortController():null;
  fetch("api/upload?id="+UP.id+"&file="+UP.i+"&offset="+UP.off,{method:"POST",headers:{"X-Requested-With":"bhaskera","Content-Type":"application/octet-stream"},body:part,signal:UP.ctl?UP.ctl.signal:undefined,credentials:"same-origin"})
    .then(function(res){ return res.json().catch(function(){ return {}; }).then(function(j){ return {s:res.status,j:j}; }); })
    .then(function(r){
      if(!UP||UP.over) return;
      if(r.s===200){ UP.off=r.j.have; UP.tries=0; UP.note=""; upTray(); return upNext(); }
      if(r.s===409&&r.j.have!=null){ UP.off=r.j.have; return upNext(); }             // the cluster already has more of this file: go on from there
      if(r.s===413&&UP.chunk>256*1024){ UP.chunk=Math.max(256*1024,Math.floor(UP.chunk/2)); return upNext(); }   // a proxy on the way allows only smaller pieces
      if(r.s===400||r.s===403||r.s===404||r.s===507) return upFail(r.j.error||"The cluster refused the upload.");
      upRetry(r.j.error||"The cluster did not answer.");
    })
    .catch(function(){ if(UP&&!UP.over) upRetry("The connection was lost."); });
}
function upRetry(why){
  UP.tries++;
  if(UP.tries>8){ UP.note=""; return upFail("Paused: the cluster cannot be reached right now. Press Retry to go on from where it stopped.",true); }
  var wait=Math.min(30,Math.pow(2,UP.tries-1));
  UP.note="Reconnecting …"; upTray();
  clearTimeout(UP.timer); UP.timer=setTimeout(function(){ UP.note=""; upNext(); },wait*1000);
}
function upFail(msg,canRetry){ UP.err=msg; UP.paused=!!canRetry; if(!canRetry) UP.over=true; upTray(); }
function upFinish(){
  UP.err=""; UP.finishing=true; upTray();
  postLaunch(Object.assign({kind:"upload",action:"finish",id:UP.id},UP.hold||{})).then(function(r){
    if(!(r.j&&r.j.ok)) return upFail((r.j&&r.j.error)||"The files arrived but could not be saved.");
    UP.over=true; UP.done=true; upTray();
    if(r.j.kind==="model") toast("Uploaded "+UP.name+". It is on the Models page.",{check:true});
    else { UP.note=r.j.warning||(r.j.parts?partsText(r.j.parts):"Done"); upTray(); }      /* a dataset: the tick in the upload box says it, no message on top */
    if(r.j.kind==="data") watchTask();
    loadModels(); setTimeout(function(){ if(UP&&UP.done){ UP=null; upTray(); } },8000);
  }).catch(function(){ upRetryFinish(); });
}
function upRetryFinish(){ UP.tries++; if(UP.tries>8) return upFail("The files arrived but the page lost the hub. Press Retry.",true); setTimeout(upFinish,2000*UP.tries); }
function upCancel(){
  if(!UP) return; var id=UP.id; UP.over=true; clearTimeout(UP.timer); if(UP.ctl) try{ UP.ctl.abort(); }catch(e){}
  UP=null; upTray(); postLaunch({kind:"upload",action:"cancel",id:id}).catch(function(){}); toast("Upload cancelled. Nothing was kept.");
}
function upTray(){
  var t=$("#uptray");
  if(!UP){ if(t) t.remove(); return; }
  if(!t){ t=document.createElement("div"); t.id="uptray"; t.setAttribute("role","status"); document.body.appendChild(t); }
  var done=UP.done?UP.total:upDoneBytes(), pct=UP.total?Math.min(100,Math.floor(100*done/UP.total)):100, secs=(Date.now()-UP.t0)/1000, rate=secs>2?done/secs:0;
  var left=rate>0&&!UP.done?Math.round((UP.total-done)/rate):null;
  var line=UP.done?"Done":UP.finishing&&!UP.err?"Saving …":formatBytes(done)+" of "+formatBytes(UP.total)+(rate?" · "+formatBytes(rate)+"/s":"")+(left!=null&&left>0?" · about "+(left>=3600?Math.round(left/3600)+" h":left>=60?Math.round(left/60)+" min":left+" s")+" left":"");
  t.classList.toggle("done",!!UP.done);
  t.innerHTML='<div class="r"><b>'+(UP.done?'<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg> Uploaded ':ic("up")+' Uploading ')+esc(UP.name)+'</b><span>'+pct+'%</span></div><div class="bar"><i style="width:'+pct+'%"></i></div>'+
    '<div class="'+(UP.err?"err":"m")+'">'+esc(UP.err||UP.note||line)+'</div>'+
    (UP.done?"":'<div class="acts">'+(UP.paused?'<button class="btn small" type="button" id="up-retry">Retry</button>':"")+(UP.over&&!UP.paused?'<button class="btn small" type="button" id="up-close">Close</button>':'<button class="btn small" type="button" id="up-cancel">Cancel</button>')+'</div>');
}
document.addEventListener("click",function(e){
  var id=e.target&&e.target.id;
  if(id==="up-cancel") upCancel();
  else if(id==="up-retry"&&UP){ UP.paused=false; UP.tries=0; UP.err=""; upTray(); if(UP.finishing) upFinish(); else upNext(); }
  else if(id==="up-close"){ var x=UP; UP=null; upTray(); if(x&&!x.done) postLaunch({kind:"upload",action:"cancel",id:x.id}).catch(function(){}); }
});
window.addEventListener("beforeunload",function(e){ if(UP&&!UP.over){ e.preventDefault(); e.returnValue=""; } });
function addModelDir(){
  var rm=(pathOpts&&pathOpts.model_removed)||[];
  openAna("Add a model folder",'<div class="srow"><label class="lbl req" for="ma-path">Folder</label><input id="ma-path" type="text" data-path="dir" spellcheck="false" autocomplete="off" placeholder="/scratch/…/models/Qwen3-8B"><div class="sub">The folder that holds config.json and the weight files (.safetensors or .bin). The files stay where they are.</div></div>'+
    '<div class="srow"><label class="lbl" for="ma-name">Name (optional)</label><input id="ma-name" type="text" maxlength="64"><div class="sub">Shown on the Models page. Leave empty to use the folder name.</div></div>'+
    '<div class="srow"><label class="lbl" for="ma-note">Note (optional)</label><textarea id="ma-note" rows="3" maxlength="2000" style="width:100%"></textarea></div>'+
    (rm.length?'<div class="srow"><label class="lbl">Removed earlier</label><div class="chips" style="display:flex;flex-wrap:wrap;gap:6px">'+rm.map(function(m){ return '<button class="btn small" type="button" data-ma-back="'+esc(m.path)+'" title="'+esc(m.path)+'">'+esc(m.name)+'</button>'; }).join("")+'</div><div class="sub">Click one to put it back on the list.</div></div>':'')+
    '<div id="ma-msg" class="sub" style="color:var(--bad)"></div><div style="display:flex;gap:8px;justify-content:flex-end;margin-top:12px"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn primary" type="button" id="ma-go">Add</button></div>');
  tipify($("#anabody"));
}
function sendModelAdd(path,name,note){
  postLaunch({kind:"modeldir",action:"add",path:path,name:name||"",note:note||""}).then(function(r){
    if(r.j&&r.j.ok){ $("#anabox").close(); toast("Added "+r.j.name+" to Models."); loadModels(); } else $("#ma-msg").textContent=(r.j&&r.j.error)||"Could not add that folder.";
  }).catch(function(){ $("#ma-msg").textContent="The page could not reach the hub."; });
}
function editModelDir(path){
  var m=((pathOpts&&pathOpts.model_dirs)||[]).filter(function(x){ return x.path===path; })[0]; if(!m) return;
  sideOpen({key:"mdir|"+path,sub:"Edit model folder",title:m.name,editing:true,
    html:'<div class="pedit"><div class="srow"><label class="lbl req" for="me-name">Name</label><input id="me-name" type="text" maxlength="64" value="'+esc(m.name)+'"><div class="sub">The name shown on this page. The folder on disk keeps its name ('+esc(m.folder||"")+').</div></div>'+
    '<div class="srow"><label class="lbl" for="me-note">Note</label><textarea id="me-note" rows="5" maxlength="2000" style="width:100%">'+esc(m.note||"")+'</textarea></div>'+
    '<div id="me-msg" class="sub" style="color:var(--bad)"></div></div>',
    actions:[xb("",'id="me-save" data-p="'+esc(path)+'"',"Save"),xb("x2",'id="me-pcancel" data-p="'+esc(path)+'"',"Cancel")]});
  tipify($("#rpbody")); var i=$("#me-name"); if(i) i.focus();
}
document.addEventListener("click",function(e){
  var t=e.target.closest&&e.target.closest("#me-pcancel"); if(t) modelDetails(t.getAttribute("data-p"));
});
document.addEventListener("click",function(e){
  var t=e.target, b=t.closest&&t.closest("[data-md]");
  if(t.id==="me-cancel"){ $("#anabox").close(); return; }
  if(t.id==="me-save"){
    var mp=t.getAttribute("data-p");
    postLaunch({kind:"modeldir",action:"edit",path:mp,name:$("#me-name").value,note:$("#me-note").value}).then(function(r){
      if(r.j&&r.j.ok){ toast("Saved."); if(RS) RS.editing=false; loadModels().then(function(){ modelDetails(mp); }); } else $("#me-msg").textContent=(r.j&&r.j.error)||"Could not save that.";
    }).catch(function(){ $("#me-msg").textContent="The page could not reach the hub."; });
    return;
  }
  if(t.id==="ma-go"){ sendModelAdd($("#ma-path").value.trim(),$("#ma-name").value,$("#ma-note").value); return; }
  if(t.getAttribute&&t.getAttribute("data-ma-back")){ sendModelAdd(t.getAttribute("data-ma-back")); return; }
  if(t.id==="md-del"){
    var dp=$("#anabody").getAttribute("data-mpath");
    postLaunch({kind:"modeldir",action:"delete",path:dp,confirm:$("#md-confirm").value.trim()}).then(function(r){
      if(r.j&&r.j.ok){ $("#anabox").close(); toast("Deleted "+dp+"."); loadModels(); } else $("#md-msg").textContent=(r.j&&r.j.error)||"Could not delete it.";
    }).catch(function(){ $("#md-msg").textContent="The page could not reach the hub."; });
    return;
  }
  if(!b) return;
  var p=b.getAttribute("data-p"), md=b.getAttribute("data-md");
  if(md==="edit"){ closeRowMenus(); editModelDir(p); return; }
  if(md==="details"){ closeRowMenus(); modelDetails(p); return; }
  if(md==="delete"){ closeRowMenus(); var dm=((pathOpts&&pathOpts.model_dirs)||[]).filter(function(x){ return x.path===p; })[0], fname=p.split("/").filter(Boolean).pop();
    openAna("Delete files of "+(dm?dm.name:fname),'<div style="margin-bottom:10px">This deletes <span class="mono">'+esc(p)+'</span>'+(dm?' ('+formatBytes(dm.bytes)+')':'')+' from disk. It cannot be undone. Jobs and recipes that use this folder will stop working.</div>'+
      '<div class="srow"><label class="lbl req" for="md-confirm">Type <b>'+esc(fname)+'</b> to confirm</label><input id="md-confirm" type="text" autocomplete="off" spellcheck="false"></div>'+
      '<div id="md-msg" class="sub" style="color:var(--bad)"></div><div style="display:flex;gap:8px;justify-content:flex-end;margin-top:12px"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn danger" type="button" id="md-del">Delete files</button></div>');
    $("#anabody").setAttribute("data-mpath",p); return; }
  if(b.getAttribute("data-sure")!=="1"){ b.setAttribute("data-sure","1"); b.textContent="Sure? Remove"; setTimeout(function(){ b.removeAttribute("data-sure"); b.textContent="Remove"; },4000); return; }
  postLaunch({kind:"modeldir",action:"remove",path:p}).then(function(r){ closeRowMenus(); toast(r.j&&r.j.ok?"Removed from the list. The files were not touched.":((r.j&&r.j.error)||"Could not remove that.")); loadModels(); });
});
function renderModels(){
  /* one list of every model: fine-tuned (registered from a run), full models, downloaded and added folders; the tabs pick a kind */
  var dl=TASKS.filter(function(t){ return t.kind==="download"&&t.what==="model"&&live(t); }), busy={};
  dl.forEach(function(t){ if(t.target) busy[t.target]=1; });
  var all=[];
  (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(v){ var r=findRun(v.run_id);
    all.push({kind:"finetuned",run:v.run_id,side:"model|"+m.name+"|"+v.version,name:m.name,note:v.note,t:Number(v.created||0)/1000||(r&&r.started)||0,
      type:"Fine-tuned",from:v.run_name||v.base_model||String(v.run_id||"").slice(0,8),fromTitle:(v.base_model?"Base model "+v.base_model+" · ":"")+"Run "+(v.run_name||v.run_id),
      ver:'v'+esc(v.version)+((v.aliases||[]).length?' '+(v.aliases||[]).map(function(a){return '<span class="chip">'+esc(a)+'</span>'}).join(" "):''),
      size:null,loss:v.eval_loss!=null&&v.eval_loss!==""?Number(v.eval_loss):(r&&r.eval_loss),
      text:[m.name,"v"+v.version,v.run_name,v.run_id,v.base_model,(v.aliases||[]).join(" "),v.note].join(" ")}); }); });
  ((pathOpts&&pathOpts.model_dirs)||[]).forEach(function(m){ if(busy[m.path]) return; var k=mkind(m);
    var from=m.source==="merged"?(m.base||""):m.source==="huggingface"?(m.repo||""):m.path.split("/").slice(-2).join("/");
    all.push({kind:k[0],path:m.path,side:"mdir|"+m.path,name:m.name,note:m.note,t:m.date||0,type:k[1],from:from,fromTitle:m.path,ver:'<span class="muted">–</span>',size:m.bytes,loss:null,
      text:[m.name,m.folder,m.path,m.repo,m.base,m.note,k[1]].join(" ")}); });
  var counts={all:all.length}; all.forEach(function(x){ counts[x.kind]=(counts[x.kind]||0)+1; });
  rfTabs("m",counts);
  var rows=all.filter(function(x){ return rfHit("m",x.text,x.kind,x.kind); }).sort(function(a,b){ return (b.t||0)-(a.t||0); });
  var showDl=RF.m.tab==="all"||RF.m.tab==="downloaded";
  $("#modcount").textContent=all.length;
  $("#modeldl").innerHTML=showDl?dl.map(function(t){
    var pr=t.total?Math.min(100,Math.round(100*(t.done||0)/t.total)):null, repo=String(t.repo||""), size=t.total?formatBytes(Math.min(t.done||0,t.total))+" of "+formatBytes(t.total):"";
    return '<tr class="dlrowt" title="'+esc(t.message||"Downloading")+'"><td><b>'+esc(repo.split("/").pop())+'</b></td><td class="muted">Downloading</td><td class="muted ell" title="'+esc(repo)+'">'+esc(repo)+'</td><td><button class="btn small" data-dl-cancel="'+esc(t.id)+'" type="button">Cancel</button></td>'+
      '<td class="num muted">'+(t.total?formatBytes(t.total):"")+'</td><td style="padding-left:24px" title="'+esc(size)+'"><span class="dlcell"><span class="dlspin" aria-hidden="true"></span><span class="dlbar sm"><i style="width:'+(pr==null?4:pr)+'%"></i></span><span class="dlpct">'+(pr==null?"…":pr+"%")+'</span></span></td><td></td></tr>';
  }).join(""):"";
  var page=pageOf("mt",rows);
  $("#models").innerHTML=rows.length?page.map(function(x){
    return '<tr data-side="'+esc(x.side)+'"><td><b>'+esc(x.name)+'</b>'+noteIc(x.note)+'</td><td>'+esc(x.type)+'</td><td class="muted ell" title="'+esc(x.fromTitle||x.from)+'">'+esc(x.from||"–")+'</td><td>'+x.ver+'</td>'+
      '<td class="num">'+(x.size!=null?formatBytes(x.size):'<span class="muted">–</span>')+'</td><td class="muted" style="padding-left:24px">'+(x.t?ago(x.t):"–")+'</td><td class="num">'+(x.loss!=null&&!isNaN(x.loss)?formatNumber(x.loss,3):'<span class="muted">–</span>')+'</td><td class="dact">'+rowActs([riaBtn("eye","Open details",'data-ropen="1"')].concat(x.run?[riaBtn("chat","Chat with it",'data-start="serve" data-run="'+esc(x.run)+'"'),riaBtn("eval","Benchmark it",'data-start="eval" data-run="'+esc(x.run)+'"')]:x.path?[riaBtn("deploy","Start inference",'data-dep-path="'+esc(x.path)+'"')]:[]),"",[])+'</td></tr>';
  }).join(""):(showDl&&dl.length?'':'<tr><td colspan="8" class="muted" style="text-align:center;padding:22px">'+(regModels===null&&!pathOpts?"Loading …":all.length?'Nothing matches the filter.':'No model yet. Register a finished run, download a model, or add a folder.')+'</td></tr>');
  sideMark();
}

/* ---- pages: Home, Train, Serve, Evaluate, Monitor (the address after # chooses one) ---- */
var PAGES={home:"Jobs",overview:"Home",train:"Training",datasets:"Datasets",evaluate:"Evaluation",serve:"Inference",access:"API access",registry:"Models",cluster:"Cluster",mlflow:"MLflow"}, pendingScroll=null;
function routeName(){ return XROUTE(); }
function setTitle(){ document.title="ExaAI"; }
/* Magnetic page buttons: the buttons at the top right of a page lean a little toward the mouse when it comes near. */
(function(){
  if(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var near=[], R=24, MAX=6, q=0, last=null;
  function step(){ q=0; var e=last; if(!e) return; if(document.documentElement.classList.contains("calm")) e={clientX:-999,clientY:-999};
    var bs=document.querySelectorAll(".view:not([hidden]) .phead :is(.btn,.xbtn)");
    near.forEach(function(b){ b._keep=false; });
    bs.forEach(function(b){ var r=b.getBoundingClientRect(); if(!r.width) return;
      var inside=e.clientX>r.left-R&&e.clientX<r.right+R&&e.clientY>r.top-R&&e.clientY<r.bottom+R;
      if(inside){ var dx=e.clientX-(r.left+r.width/2), dy=e.clientY-(r.top+r.height/2);
        var tx=Math.max(-MAX,Math.min(MAX,dx*.18)), ty=Math.max(-MAX,Math.min(MAX,dy*.3));
        b.classList.add("mag"); b.style.transform="translate("+tx.toFixed(1)+"px,"+ty.toFixed(1)+"px)"; b._keep=true; if(near.indexOf(b)<0) near.push(b); } });
    near=near.filter(function(b){ if(b._keep) return true; b.classList.remove("mag"); b.style.transform=""; return false; });   /* springs back */
  }
  document.addEventListener("pointermove",function(e){ if(e.pointerType!=="mouse") return; last=e; if(!q) q=requestAnimationFrame(step); },{passive:true});
  document.addEventListener("pointerleave",function(){ last={clientX:-999,clientY:-999}; step(); });
})();
/* Skeleton handoff: a page or dialog that opens shows grey placeholders first, then fades into its content once that is ready. */
var SK_PAGE='<div class="sc"><i class="hd"></i><div class="sr"><i class="in"></i><i class="in s"></i></div></div><div class="sc">'+Array(7).join('<div class="sr"><i></i><i class="s"></i><i class="s"></i><i class="s"></i></div>')+'</div>';
var SK_FORM=Array(5).join('<div class="sr"><i class="lb"></i></div><div class="sr"><i class="in"></i></div>');
function skelOn(host,top,html,ready){
  if(!host||(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)) return;
  var old=host.querySelector(":scope>.skel"); if(old) old.remove();
  var pos0=host.style.position; if(getComputedStyle(host).position==="static") host.style.position="relative";   /* only while the placeholder shows: the job panel inside a page is placed against the content area */
  var bg=getComputedStyle(host).backgroundColor; if(!bg||bg==="rgba(0, 0, 0, 0)"||bg==="transparent") bg=getComputedStyle(document.body).backgroundColor;
  var d=document.createElement("div"); d.className="skel"; d.setAttribute("aria-hidden","true"); d.style.top=top+"px"; d.style.background=bg; d.innerHTML=html; host.appendChild(d);
  if(host.tagName!=="DIALOG"){ d.style.bottom="auto"; d.style.height=Math.max(host.offsetHeight-top, innerHeight-host.getBoundingClientRect().top-top-24)+"px"; }   /* a short page still gets a full skeleton */
  var t0=performance.now();
  (function done(){ if(ready&&!ready()&&performance.now()-t0<8000) return setTimeout(done,80);
    setTimeout(function(){ d.classList.add("out"); setTimeout(function(){ d.remove(); if(!host.querySelector(":scope>.skel")) host.style.position=pos0; },220); }, Math.max(0,240-(performance.now()-t0))); })();
}
(function(){ var show=HTMLDialogElement.prototype.showModal;
  HTMLDialogElement.prototype.showModal=function(){ show.apply(this,arguments); if(this.id==="bye") return;
    var head=this.querySelector(".dlg-head"), me=this;
    skelOn(this, head?head.offsetHeight:0, SK_FORM, me.id==="startbox"?function(){ return !!launchForm.opts; }:null); };
})();
var lastRoute=null;
function route(){
  var r=routeName(), pre=document.getElementById("preroute"); if(pre) pre.remove();
  Array.prototype.forEach.call(document.querySelectorAll(".view"),function(v){ v.hidden=v.getAttribute("data-view")!==r; });
  if(r!==lastRoute){ lastRoute=r; var vw=document.querySelector('.view[data-view="'+r+'"]'), ph=vw&&vw.querySelector(".phead");
    if(vw) skelOn(vw, ph?ph.offsetTop+ph.offsetHeight:0, SK_PAGE, function(){ return !!state; }); }
  Array.prototype.forEach.call(document.querySelectorAll("#sidenav .ni"),function(g){ var on=g.getAttribute("data-nav")===r; g.classList.toggle("on",on); if(on) g.setAttribute("aria-current","page"); else g.removeAttribute("aria-current"); });
  if(r!=="home"&&JS.sel!=null) jselect(null);
  closePop(); document.body.classList.remove("nav"); if(RS&&({data:"datasets",run:"train",model:"registry",mdir:"registry",eval:"evaluate",person:"access"})[RS.key.split("|")[0]]!==r) sideClose();
  var ng=$("#ngrid"); if(ng&&ng.children.length) fitNodes(ng.children.length);
  setTitle();
  var sc=pendingScroll, t; pendingScroll=null; t=sc&&document.querySelector(sc);
  if(t&&!t.hidden){ if(t.tagName==="DETAILS") t.open=true; t.scrollIntoView({block:"start"}); } else $("#content").scrollTop=0;
}
function go(page,scroll){ pendingScroll=scroll||null; var slug=XSLUG[page]||page; if(XCUR!==slug){ XCUR=slug; try{ history.pushState(null,"",XBASE+slug+location.search); }catch(e){} } route(); window.dispatchEvent(new Event("xroute")); }   /* xroute: the page changed */
window.addEventListener("popstate",function(){ var p=location.pathname.split("/"); XCUR=p[p.length-1]; route(); window.dispatchEvent(new Event("xroute")); });
window.addEventListener("hashchange",function(){ var h=/^#\/(\w*)/.exec(location.hash||""); if(!h) return; var pg=XFROM(h[1]); XCUR=""; try{ history.replaceState(null,"",XBASE+XSLUG[pg]+location.search); }catch(e){} go(pg); });   /* an old #/page typed into an open tab */
/* Links written as #/page go through the same path, so the address never gets a # */
document.addEventListener("click",function(e){ var a=e.target.closest&&e.target.closest('a[href^="#/"]'); if(!a||e.defaultPrevented||e.ctrlKey||e.metaKey||e.shiftKey) return; e.preventDefault(); go(XFROM(a.getAttribute("href").slice(2))); });
window.addEventListener("xroute",function(){ if(routeName()==="overview") setTimeout(drawHomeCharts,0); });   /* charts measure their card: draw when Home is shown */

/* ---- what the menus and the page cards offer: one definition for both ---- */
var MENU_ICONS={
 funnel:'<svg viewBox="0 0 24 24"><path d="M4 5h16l-6 7v6l-4 2v-8z"/></svg>',
 split:'<svg viewBox="0 0 24 24"><path d="M4 12h6M10 12l4-6h6M10 12l4 6h6M17 3l3 3-3 3M17 15l3 3-3 3"/></svg>',
 tokens:'<svg viewBox="0 0 24 24"><rect x="3" y="8" width="5" height="8" rx="1"/><rect x="9.5" y="8" width="5" height="8" rx="1"/><rect x="16" y="8" width="5" height="8" rx="1"/></svg>',
 up:'<svg viewBox="0 0 24 24"><path d="M12 16V4M7 9l5-5 5 5M5 20h14"/></svg>',
 text:'<svg viewBox="0 0 24 24"><path d="M5 6h14M5 11h14M5 16h9"/></svg>',
 image:'<svg viewBox="0 0 24 24"><rect x="4" y="5" width="16" height="14" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M5 17l5-4 4 3 3-2 3 3"/></svg>',
 data:'<svg viewBox="0 0 24 24"><ellipse cx="12" cy="6.5" rx="6.5" ry="2.5"/><path d="M5.5 6.5v11c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5v-11M5.5 12c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5"/></svg>',
 code:'<svg viewBox="0 0 24 24"><path d="M9 8l-4 4 4 4M15 8l4 4-4 4"/></svg>',
 play:'<svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5z"/></svg>',
 resume:'<svg viewBox="0 0 24 24"><path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/></svg>',
 chat:'<svg viewBox="0 0 24 24"><path d="M5 6h14a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1h-8l-4 3v-3H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z"/></svg>',
 box:'<svg viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/></svg>',
 bench:'<svg viewBox="0 0 24 24"><path d="M5 20V10M12 20V4M19 20v-7"/></svg>',
 compare:'<svg viewBox="0 0 24 24"><rect x="4" y="5" width="7" height="14" rx="1.5"/><rect x="13" y="9" width="7" height="10" rx="1.5"/></svg>',
 save:'<svg viewBox="0 0 24 24"><path d="M6 4h12v16l-6-4-6 4z"/></svg>',
 chart:'<svg viewBox="0 0 24 24"><path d="M4 19h16M6 15l4-5 3 3 5-7"/></svg>',
 nodes:'<svg viewBox="0 0 24 24"><circle cx="12" cy="5.5" r="2"/><circle cx="5.5" cy="18" r="2"/><circle cx="18.5" cy="18" r="2"/><path d="M12 7.5v4M12 11.5l-5 5M12 11.5l5 5"/></svg>',
 chip:'<svg viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/></svg>',
 list:'<svg viewBox="0 0 24 24"><path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"/></svg>',
 book:'<svg viewBox="0 0 24 24"><path d="M5 5a2 2 0 0 1 2-2h12v16H7a2 2 0 0 0-2 2z"/><path d="M5 19V5"/></svg>',
 help:'<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M9.7 9.5a2.4 2.4 0 1 1 3.4 2.2c-.7.4-1.1.9-1.1 1.8M12 16.6h.01"/></svg>',
 folder:'<svg viewBox="0 0 24 24"><path d="M4 7a1 1 0 0 1 1-1h4l2 2h8a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1z"/></svg>',
 wrench:'<svg viewBox="0 0 24 24"><path d="M14.5 6.5a4 4 0 0 0 5 5L11 20a2.1 2.1 0 0 1-3-3z"/></svg>',
 logout:'<svg viewBox="0 0 24 24"><path d="M10 5H6a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h4M14 8l4 4-4 4M18 12H9"/></svg>'
};
function menuItem(o){
  var inner='<span class="mic">'+MENU_ICONS[o.ic]+'</span><span class="mt"><b>'+esc(o.t)+'</b>'+(o.d?'<span>'+esc(o.d)+'</span>':"")+'</span>', cls="mi"+(o.cls?" "+o.cls:"")+(o.off?" off":"");
  if(o.sub){   /* a card with a second link inside it (MLflow and its GPU charts) */
    var main=o.href?'<a class="mi-main" href="'+esc(o.href)+'" target="_blank" rel="noopener">'+inner+'</a>':'<span class="mi-main">'+inner+'</span>';
    var sub=o.sub.href?'<a class="mi-sub" href="'+esc(o.sub.href)+'" target="_blank" rel="noopener">'+esc(o.sub.t)+'</a>':'<span class="mi-sub off">'+esc(o.sub.t)+'</span>';
    return '<div class="'+cls+' mi-two" role="menuitem">'+main+sub+'</div>';
  }
  if(o.href) return '<a class="'+cls+'" role="menuitem" href="'+esc(o.href)+'"'+(o.href.charAt(0)==="#"?"":' target="_blank" rel="noopener"')+'>'+inner+'</a>';
  return '<button type="button" class="'+cls+'" role="menuitem" '+(o.attrs||"")+(o.off?" disabled":"")+'>'+inner+'</button>';
}
function menuColumn(title,items){ return '<div class="mcol">'+(title?'<div class="mh">'+esc(title)+'</div>':"")+(Array.isArray(items)?items.map(menuItem).join(""):items)+'</div>'; }
function cards(list){ return list.map(function(o){ return menuItem(Object.assign({cls:"acard"},o)); }).join(""); }
var DOCS_SOURCE="https://github.com/kishoryd/Bhaskera";
function offer(){
  var s=state||{}, o=pathOpts||{}, pl=s.portal||{}, jobs=s.jobs||[], offers={};
  var ready=(o.recipes||[]).filter(function(r){return r.ready||r.shared}).length;
  var run=jobs.filter(function(j){return j.linked&&(j.kind||"train")==="train"})[0];
  var refs=[]; (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(v){ refs.push({m:m.name,v:v}); }); });
  offers.text={ic:"text",t:"Language model",d:"Fine-tune an LLM on text",attrs:'data-open="recipe" data-ckind="text"'};
  offers.image={ic:"image",t:"Multimodal model",d:"Fine-tune on images, video or audio with text",attrs:'data-open="recipe" data-ckind="multimodal"'};
  offers.prep={ic:"tokens",t:"Tokenize data",d:"Turn raw files into training data once, for every recipe to reuse",attrs:'data-open="recipe" data-mode="raw"'};
  offers.train={ic:"play",t:"From a saved recipe",d:ready?ready+(ready===1?" recipe is ready":" recipes are ready"):"Pick a recipe and the nodes",attrs:'data-open="train"'};
  offers.sweep={ic:"list",t:"Hyperparameter sweep",d:"One run per learning rate or rank, compared side by side",attrs:'data-open="sweep"'};
  offers.resume={ic:"resume",t:"Resume from checkpoint",d:"Continue a stopped run where it left off",attrs:'data-open="resume"'};
  var chatReady=jobs.some(function(j){return j.kind==="serve"&&j.state==="RUNNING"&&j.serve&&j.serve.ready});   /* an endpoint is up: its chat; else start one */
  offers.saved=refs.slice(0,5).map(function(x){
    var base=(x.v.base_model||"").split("/").filter(Boolean).pop()||"", al=(x.v.aliases||[]).join(", ");
    return {ic:"box",t:x.m+":"+x.v.version,d:[base,al].filter(Boolean).join(" · ")||"saved model",attrs:'data-open="serve" data-run="'+esc(x.v.run_id)+'"'};
  });
  offers.dataadd={ic:"folder",t:"Register a folder",d:"Give files on the cluster a name and a version",attrs:'data-act="data-register"'};
  offers.bench={ic:"bench",t:"Benchmark",d:"Standard tests or your own, on one or several models",attrs:'data-open="eval"'};
  offers.register={ic:"save",t:"Register model",d:"Keep a trained model under a name and version",attrs:'data-open="register"'};
  offers.owntest={ic:"list",t:"Add a test of your own",d:"Turn a file of questions and answers into a test",attrs:'data-open="eval" data-own="open"'};
  offers.recommend={ic:"wrench",t:"Estimate resources",d:"Method, GPUs and nodes for a model size",attrs:'data-open="tools" data-tool="recommend"'};
  offers.modeladd={ic:"folder",t:"Add a folder",d:"A model already on the cluster, or one you removed",attrs:'data-act="model-add"'};
  offers.export={ic:"box",t:"Save as full model",d:"Your trained adapter plus its base model, as one model that runs on its own",attrs:'data-open="tools" data-tool="export"'};
  offers.clean={ic:"funnel",t:"Clean and filter data",d:"Drop broken rows and duplicates, mask personal data",attrs:'data-open="tools" data-tool="clean"'};
  offers.split={ic:"split",t:"Split data",d:"Make training, validation and test parts",attrs:'data-open="tools" data-tool="split"'};
  offers.judge={ic:"compare",t:"LLM judge",d:"A stronger model scores the answers, or code tests check them",attrs:'data-open="tools" data-tool="judge"'};
  offers.mlflow={ic:"chart",t:"MLflow",d:"Experiments, runs, the model registry and the GPU charts",href:MLFLOW,off:PROXY&&!pl.mlflow,
    sub:PROXY?null:{t:run?"GPU charts (Grafana) of job #"+run.id:"GPU charts (Grafana): open while a training job runs",href:run?"http://grafana-"+run.id+".localhost:"+PORT+"/":""}};
  /* every part of MLflow, one entry each (the Ray Dashboard and GPU charts of a job are on its card) */
  var last=(s.runs||[]).filter(function(r){return r.run_id&&r.experiment_id});
  offers.mlpages=(PROXY&&!pl.mlflow)?[]:[
    {ic:"chart",t:"Experiments and runs",d:"Every run with its settings and results",href:MLFLOW+"#/experiments"},
    {ic:"box",t:"Model registry",d:"Registered models, versions and aliases",href:MLFLOW+"#/models"},
    last.length>1?{ic:"compare",t:"Compare runs",d:"The last "+Math.min(5,last.length)+" runs side by side",href:mlCompare(last.slice(0,5))}:null,
    last.length?{ic:"chart",t:"Loss curves",d:"Latest run: "+last[0].name,href:mlRun(last[0],"model-metrics")}:null,
    last.length?{ic:"chip",t:"GPU and memory",d:"Latest run: system metrics while it trained",href:mlRun(last[0],"system-metrics")}:null,
    last.length?{ic:"folder",t:"Artifacts",d:"Latest run: recipe, logs and saved adapter",href:mlRun(last[0],"artifacts")}:null].filter(Boolean);
  offers.files=PROXY&&pl.files?{ic:"folder",t:"Files",d:"Your run folder in the portal",href:pl.files}:null;
  offers.active=PROXY&&pl.jobs?{ic:"list",t:"Active jobs",d:"The portal's own job list",href:pl.jobs}:null;
  offers.refs=refs.length;
  return offers;
}
/* Settings in the account menu. Each one is kept in this browser only. */
function setOn(k){ try{
  if(k==="dark") return isDark();
  if(k==="charts"){ var c=document.getElementById("home-charts"); return !c||c.checked; }
  if(k==="notify") return localStorage.getItem("exaai.notify")!=="off"&&"Notification" in window&&Notification.permission==="granted";
  if(k==="calm") return localStorage.getItem("exaai.calm")==="1";
  if(k==="hover") return localStorage.getItem("exaai.hoverMenus")!=="off";
}catch(e){} return false; }
function settingsHtml(){
  var row=function(k,t,tip){ return '<label class="tgl" title="'+esc(tip)+'"><input type="checkbox" role="switch" data-set="'+k+'"'+(setOn(k)?" checked":"")+'><span class="tgl-t" aria-hidden="true"></span><span>'+esc(t)+'</span></label>'; };
  return '<div class="pmh">Settings</div><div class="psets">'+
    row("dark","Dark theme","Switch between the light and dark look")+
    row("charts","Charts on Home","Show the two charts on the Home page")+
    row("notify","Alert when a job ends","A desktop notification when one of your jobs finishes or fails, while this page is open")+
    row("hover","Open menus on hover","Menus open when the mouse rests on them; turn off to open them by clicking")+
    row("calm","Less motion","Turn off animations and sliding effects")+
    '<button type="button" class="pslink" data-setact="filters" title="Pages open with all items shown again">Forget saved filters</button></div>'; }
function applyCalm(){ document.documentElement.classList.toggle("calm",setOn("calm")); }
applyCalm();
document.addEventListener("change",function(e){ var i=e.target; if(!i.matches||!i.matches("#pop [data-set]")) return; var k=i.getAttribute("data-set"), v=i.checked;
  try{
    if(k==="dark"){ if(v!==isDark()){ window.KEEP_POP=1; try{ $("#theme").click(); } finally{ window.KEEP_POP=0; } } }
    else if(k==="charts"){ var c=document.getElementById("home-charts"); if(c&&c.checked!==v){ c.checked=v; c.dispatchEvent(new Event("change")); } }
    else if(k==="calm"){ localStorage.setItem("exaai.calm",v?"1":"0"); applyCalm(); }
    else if(k==="hover"){ localStorage.setItem("exaai.hoverMenus",v?"on":"off"); }
    else if(k==="notify"){ localStorage.setItem("exaai.notify",v?"on":"off");
      if(v){ if(!("Notification" in window)){ i.checked=false; toast("This browser cannot show desktop alerts."); }
        else if(Notification.permission==="denied"){ i.checked=false; toast("The browser blocks alerts for this page. Allow notifications in the site settings, then turn this on again."); }
        else if(Notification.permission==="default"){ localStorage.setItem("exaai.notifyAsked","1"); Notification.requestPermission().then(function(r){ i.checked=r==="granted"; if(r!=="granted") toast("Alerts stay off: the browser did not allow them."); }); } } }
  }catch(x){} });
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#pop [data-setact=filters]"); if(!b) return;
  try{ Object.keys(localStorage).forEach(function(k){ if(k.indexOf("exa-fq-")===0||k.indexOf("exa-ft-")===0) localStorage.removeItem(k); }); }catch(x){}
  if(b._t) clearTimeout(b._t); else b._h=b.textContent; b.textContent="Forgotten"; b.classList.add("done");
  b._t=setTimeout(function(){ b.textContent=b._h; b.classList.remove("done"); b._t=0; },1400); });
function renderMenus(){
  var offers=offer(), s=state||{}, ok=function(a){ return a.filter(Boolean); };
  var base=/^https?:\/\//.test(s.docs_url||"")?s.docs_url:"";
  MENUS.docs=popGroup("Learn",[
      {ic:"book",t:"User manual",d:"Everything, with commands",href:base||"#",off:!base},
      {ic:"play",t:"Getting started",d:"From data to a model you can use",href:base?base+"workflow/":"#",off:!base},
      {ic:"help",t:"Glossary",d:"What a recipe, an adapter or a step is",attrs:'data-dialog="guide"'}])+"<hr>"+
    popGroup("Reference",[
      {ic:"text",t:"Recipes and methods",d:"QLoRA, DDP, FSDP2, HSDP, Pipeline",href:base?base+"recipes/":"#",off:!base},
      {ic:"box",t:"Models and registry",d:"Save, name and find your models",href:base?base+"registry/":"#",off:!base},
      {ic:"wrench",t:"Troubleshooting",d:"Where it breaks and what to do",href:base?base+"troubleshooting/":"#",off:!base},
      {ic:"code",t:"Source code",d:"The project on GitHub",href:DOCS_SOURCE}]);
  var pl=s.portal||{};
  $("#nav-docs").href=base||"#"; $("#nver").textContent="ExaAI "+(s.version||"");
  var wd=s.workdir||"", others=(s.workdirs||[]).filter(function(p){return p!==wd}).slice(0,4), base_=function(p){ return p.split("/").filter(Boolean).pop()||p; };
  /* account menu: who, the run folder (click copies the path), settings, then two actions */
  var frow=function(p,act,tip,sub){ return '<button type="button" class="xmi arow" role="menuitem" data-act="'+act+'" data-path="'+esc(p)+'" title="'+esc(tip)+'">'+
    '<span class="pic">'+MENU_ICONS.folder+'</span><span class="am"><b>'+esc(base_(p))+'</b><span class="ap">'+esc(sub||p)+'</span></span>'+
    (act==="wd-copy"?'<span class="acp" aria-hidden="true">'+ic("copy")+'</span>':'')+'</button>'; };
  var folders=wd?'<div class="pmh">Run folder</div>'+frow(wd,"wd-copy","Copy the path: "+wd)+
    (others.length?'<div class="pmh">Recent folders</div>'+others.map(function(p){ return frow(p,"wd-open","Copies the command that opens a second page on "+p); }).join(""):""):"";
  var urow=function(icn,t,tip,attrs){ return '<button type="button" class="xmi arow one" role="menuitem" '+attrs+' title="'+esc(tip)+'"><span class="pic">'+MENU_ICONS[icn]+'</span><span>'+esc(t)+'</span></button>'; };
  var un=String(s.user||"");
  MENUS.user='<div class="acct"><div class="ahead"><span class="aav" aria-hidden="true">'+esc(un.charAt(0).toUpperCase()||"?")+'</span><span class="aid"><b>'+esc(un)+'</b><span>'+esc(s.cluster||"")+'</span></span></div>'+
    folders+(folders?"<hr>":"")+settingsHtml()+"<hr>"+
    urow("save","Hugging Face access","Your key, for private and gated repositories",'data-act="dl-access"')+
    urow("logout","Log out",PROXY?"Sign out of the portal":"Stop this page; your jobs keep running",'data-act="logout"')+'</div>';
  var groupHeading=function(t){ return '<div class="agh">'+esc(t)+'</div>'; };
  $("#ag-monitor").innerHTML=(offers.mlpages.length?cards(offers.mlpages):'<p class="muted">MLflow is not available in this session.</p>')+
    (offers.files||offers.active?groupHeading("Portal")+cards(ok([offers.files,offers.active])):"");
  // Home: who, and four numbers that lead to the pages
  $("#home-title").textContent="Home";
  var jobs=s.jobs||[], running=jobs.filter(function(j){return j.state==="RUNNING"}).length, queued=jobs.filter(function(j){return j.state==="PENDING"}).length;
  var runs=s.runs||[], benched=runs.filter(function(r){return r.lm_scores&&Object.keys(r.lm_scores).length}).length;
  var dk=s.disk, dw=$("#diskwarn");
  if(dk&&dk.low){ dw.hidden=false; dw.textContent="The disk with your run folder ("+dk.path+") has only "+dk.free_gb+" GB free of "+dk.total_gb+" GB. Checkpoints can be large (about 1 GB for a LoRA run of a 14B model, but around 140 GB for a full fine-tune of it): save them on a disk with more room (New run, Create recipe, Checkpoints, Save them in), or clear old runs and checkpoints."; } else { dw.hidden=true; }
  var energyTotal=null; runs.forEach(function(r){ if(r.energy_kwh!=null) energyTotal=(energyTotal||0)+r.energy_kwh; });
  var tile=function(k,v,sub,attrs){ return '<button type="button" class="sumtile" '+attrs+'><span class="k">'+esc(k)+'</span><span class="v">'+v+'</span><span class="s" title="'+esc(sub)+'">'+esc(sub)+'</span></button>'; };
  var fin=runs.filter(function(r){return r.status==="FINISHED"}).length, bad=runs.filter(function(r){return r.status==="FAILED"||r.status==="KILLED"}).length;
  var nver=0; (regModels||[]).forEach(function(m){ nver+=(m.refs||[]).length; });
  var jr=jrows(), live=jr.filter(function(r){ return r.st==="running"||r.st==="queued"||r.st==="serving"; }), failed=jr.filter(function(r){ return r.st==="failed"&&!r.fixed; });
  $("#home-meta").textContent=(s.user?"Account "+s.user:"")+(s.cluster?" · "+s.cluster:"");
  // one line of status instead of a wall of tiles
  var gs=JS.gsum, gfree=gs?gs.f:null, gall=gs?gs.g:0;
  /* At a glance: one line per thing, the number on the right and a way into its page; GPUs and GPU hours carry a thin bar */
  var cr=s.credits, row=function(icon,k,sub,v,attrs,bar){ return '<button type="button" class="gl" '+attrs+'><span class="gi">'+ic(icon)+'</span><span class="gk">'+esc(k)+(sub?'<small>'+esc(sub)+'</small>':'')+'</span><span class="gv">'+v+'</span>'+ic("chevr","gc")+(bar!=null?'<span class="gbar"><i style="width:'+Math.max(0,Math.min(100,bar)).toFixed(1)+'%"></i></span>':'')+'</button>'; };
  var nfold=((pathOpts&&pathOpts.model_dirs)||[]).length, nds=((pathOpts&&pathOpts.datasets)||[]).length, ntr=(regModels||[]).length;
  var fin2=runs.filter(function(r){return r.status==="FINISHED"}).length, live2=runs.filter(function(r){return r.status==="RUNNING"}).length;
  $("#sumrow").innerHTML=(gfree!=null?row("mon","GPUs free",gs.p,gfree.toLocaleString()+'<small> of '+gall.toLocaleString()+'</small>','data-go="cluster"',gall?100*gfree/gall:0):"")+
    row("train","Training runs",live2?live2+" running · "+fin2+" finished":fin2+" finished",String(runs.length),'data-go="train" data-scroll="#runsec"')+
    row("reg","Models",ntr+" trained · "+nfold+(nfold===1?" folder":" folders"),String(ntr+nfold),'data-go="registry"')+
    row("data","Datasets",nds===1?"1 dataset":nds+" datasets",String(nds),'data-go="datasets"')+
    (cr&&!cr.error&&cr.used!=null?row("chart","GPU hours used",cr.total?"of "+Math.round(cr.total).toLocaleString("en-US")+" in your allocation":"this allocation",Math.round(+cr.used||0).toLocaleString("en-US"),'data-go="cluster"',cr.total?100*(+cr.used||0)/cr.total:null):"");
  // recent runs, newest first, a page at a time
  var recent=pageOf("hr",runs.slice().sort(function(a,b){ return (b.started||0)-(a.started||0); }));
  $("#home-runs").innerHTML=recent.length?'<ul class="hlist">'+recent.map(function(r){
      return '<li data-hrun="'+esc(r.run_id)+'"><div class="hm"><b>'+esc(r.name)+'</b><span>'+(r.started?"started "+ago(r.started):"")+(r.eval_loss!=null?" · eval loss "+formatNumber(r.eval_loss,3):r.loss!=null?" · loss "+formatNumber(r.loss,3):"")+'</span></div>'+runBadge(r)+'</li>'; }).join("")+'</ul>'
    :'<div class="hempty">No runs yet.</div>';
  // recently added models and datasets, newest first
  var added=[];
  ((pathOpts&&pathOpts.model_dirs)||[]).forEach(function(m){ added.push({t:m.date||0,h:'<li data-hgo="mdir" data-p="'+esc(m.path)+'"><div class="hm"><b><span class="htag m">Model</span>'+esc(m.name)+'</b><span>'+(m.source==="merged"?"Full model"+(m.base?" from "+esc(m.base):""):m.source==="folder"?"Added folder":m.source==="upload"?"Uploaded":"Hugging Face · "+esc(m.repo||""))+'</span></div><span class="hr">'+(m.date?ago(m.date):"")+'</span></li>'}); });
  ((pathOpts&&pathOpts.datasets)||[]).forEach(function(d){ var v=d.versions[0]; added.push({t:v.created||0,h:'<li data-hgo="data" data-n="'+esc(d.name)+'" data-v="'+esc(v.version)+'"><div class="hm"><b><span class="htag d">Dataset</span>'+esc(d.name)+' v'+esc(v.version)+'</b><span>'+(v.kind==="tokenized"?"Tokenised":"Raw")+(v.rows!=null?" · "+Number(v.rows).toLocaleString()+" rows":"")+'</span></div><span class="hr">'+(v.created?ago(v.created):"")+'</span></li>'}); });
  added.sort(function(a,b){ return b.t-a.t; });
  drawHomeCharts();
  $("#home-new").innerHTML=added.length?'<ul class="hlist">'+pageOf("ha",added).map(function(x){ return x.h; }).join("")+'</ul>':'<div class="hempty">No models or datasets yet.</div>';
}
document.addEventListener("click",function(e){
  var t=e.target, li;
  if(!t.closest||!t.closest("#home-new,#home-runs")) return;
  if(t.closest("[data-start]")) return;
  if((li=t.closest("[data-hrun]"))){ go("train"); runDetails(li.getAttribute("data-hrun")); return; }
  if((li=t.closest("[data-hjob]"))){ go("home"); jselect(Number(li.getAttribute("data-hjob"))); return; }
  if((li=t.closest("[data-hgo]"))){ var k=li.getAttribute("data-hgo"); if(k==="mdir"){ go("registry"); modelDetails(li.getAttribute("data-p")); } else { go("datasets"); analyseData(li.getAttribute("data-n"),li.getAttribute("data-v")); } }
});
var MENUS={docs:"",user:""};
function closeMenus(){ closePop(); }
$("#brand").addEventListener("click",function(e){ e.preventDefault(); closeMenus(); go("home"); });
document.addEventListener("click",function(e){
  var it=e.target.closest(".mi,.sumtile,.h2row [data-open],.phact [data-open],.ni,.xmi,.hstrip [data-go],.glance [data-go],.hlist [data-go],.hmore [data-go]"); if(!it||it.classList.contains("off")) return;
  if(it.getAttribute("data-act")==="wd-copy"){ var wp=it.getAttribute("data-path")||"";      /* the menu stays open; the row says it worked */
    (navigator.clipboard?navigator.clipboard.writeText(wp):Promise.reject()).then(function(){ rowCopied(it); }).catch(function(){ window.prompt("Copy this:",wp); });
    return; }
  closeMenus();
  var kind=it.getAttribute("data-open"), gp=it.getAttribute("data-go"), sc=it.getAttribute("data-scroll"), dg=it.getAttribute("data-dialog"), act=it.getAttribute("data-act");
  if(act==="logout"){ askLogout(); return; }
  if(act==="wd-copy"||act==="wd-open"){
    var p=it.getAttribute("data-path")||"", text=act==="wd-copy"?p:"bhaskera-dashboard ray --workdir '"+p.replace(/'/g,"'\\''")+"'";
    var said=act==="wd-copy"?"Path copied.":"Command copied. Run it in a terminal on the cluster: it opens a second page on that folder, this one keeps running.";
    (navigator.clipboard?navigator.clipboard.writeText(text):Promise.reject()).then(function(){ toast(said); }).catch(function(){ window.prompt("Copy this:",text); });
    return;
  }
  if(act&&act.indexOf("dl-")===0){ openDl(act.slice(3)); return; }
  if(act==="data-register"){ openData(); return; }
  if(act==="model-add"){ addModelDir(); return; }
  if(act==="up-data"||act==="up-model"){ openUpload(act==="up-data"?"data":"model"); return; }
  if(kind){
    launchForm.hours="";
    if(it.getAttribute("data-tool")) launchForm.tl.tool=it.getAttribute("data-tool");
    if(kind==="recipe"){
      var ck=it.getAttribute("data-ckind"), mode=it.getAttribute("data-mode"), meth=it.getAttribute("data-method");
      if(ck){ var cm=((launchForm.opts&&launchForm.opts.model_catalog)||[]).filter(function(m){return m.path===launchForm.rc.model})[0]; launchForm.rc.kind=ck; if(cm&&cm.kind!==ck){ launchForm.rc.model=""; launchForm.rc.modelOther=false; } }
      if(meth) launchForm.rc.method=meth;
      else if(ck&&(launchForm.rc.method==="custom"||(ck==="multimodal"&&launchForm.rc.method==="qlora"))) launchForm.rc.method="";
      launchForm.rc.prepOnly=mode==="raw"; if(mode) launchForm.rc.dataMode=mode; else if(ck) launchForm.rc.dataMode="";
    }
    launchForm.own.open=it.getAttribute("data-own")==="open";
    openStart(kind, it.getAttribute("data-run"));
    if(launchForm.own.open) setTimeout(function(){ var d=document.querySelector("[data-own='1']"); if(d){ d.scrollIntoView({block:"center"}); var n=$("#f-tname"); if(n) n.focus(); } },60);
    return;
  }
  if(dg){ $("#"+dg).showModal(); return; }
  if(gp){ go(gp, sc); return; }
  if(sc){ var t=document.querySelector(sc); if(t&&!t.hidden){ if(t.tagName==="DETAILS") t.open=true; t.scrollIntoView({behavior:"smooth",block:"start"}); } }
});

/* ---- log out ---- */
function askLogout(){
  $("#bye-text").textContent=PROXY?"This signs you out of the portal. Jobs you started keep running, and you can open ExaAI again from the portal.":
    "This stops the dashboard, also for anyone else who has it open from this account. Jobs keep running. To leave without stopping it, close this tab.";
  $("#bye-ok").disabled=false; $("#bye").showModal();
}
$("#bye-cancel").addEventListener("click",function(){ $("#bye").close(); });
$("#bye-ok").addEventListener("click",function(){
  $("#bye-ok").disabled=true;
  api("api/logout",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:"{}"}).then(function(r){
    $("#bye").close();
    if(!r.j||!r.j.ok){ toast("Could not log out: "+((r.j&&r.j.error)||"the hub did not answer")); return; }
    if(r.j.mode==="portal"){ var pl=(state&&state.portal)||{}; location.href=pl.logout||"/logout"; return; }
    var lg=$("#brand svg.xlogo"); document.body.innerHTML='<main class="byepage"><div class="byebrand">'+(lg?lg.outerHTML:'<b>ExaAI</b>')+'</div>'+
      '<h1>You are logged out</h1><p>Your jobs keep running on the cluster.</p>'+
      '<div class="byestep"><span>Run your ssh command again, then reload.</span></div>'+
      '<button type="button" class="btn primary" onclick="location.reload()">Reload</button></main>';
  }).catch(function(){ $("#bye").close(); toast("The page could not reach the hub."); });
});

/* ---- compare benchmarked models ---- */
var compareSelection={};
function evStats(r){
  var sc=r.lm_scores||{}, ks=Object.keys(sc), d=[], best=null, worst=null;
  ks.forEach(function(k){ var x=sc[k]; if(x&&x.tuned!=null&&x.base!=null){ d.push(x.tuned-x.base); if(!best||x.tuned-x.base>best.d) best={k:k,d:x.tuned-x.base}; if(!worst||x.tuned-x.base<worst.d) worst={k:k,d:x.tuned-x.base}; } });
  return {n:ks.length,avg:d.length?d.reduce(function(a,b){return a+b},0)/d.length:null,best:best,worst:d.length>1?worst:null};
}
function evChange(v){ return v==null?'<span class="muted">–</span>':'<span class="'+(v>0.005?"evup":v<-0.005?"evdown":"muted")+'">'+(v>=0?"+":"")+(100*v).toFixed(1)+'</span>'; }
/* the Evaluation row's menu: the same actions as its side panel */
function evItems(r,reg){
  var rid=esc(r.run_id), on=!!compareSelection[r.run_id], it=[], b=function(a,l){ return '<button class="btn small" '+a+'>'+l+'</button>'; };
  it.push(b('data-cmp="'+rid+'" title="'+(on?"Take it out of the comparison":"Add it to the comparison")+'"',on?"Stop comparing":"Compare"));
  if(r.has_model) it.push(b('data-start="eval" data-run="'+rid+'"',"Benchmark again"),b('data-start="serve" data-run="'+rid+'"',"Chat"));
  if(r.has_model&&!reg.length) it.push(b('data-start="register" data-run="'+rid+'"',"Register model"));
  return it;
}
var EJF={q:"",tab:"all"};
document.addEventListener("input",function(e){ if(e.target.id==="ejq"){ EJF.q=e.target.value; renderEvJobs(); } });
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#ejtabs [data-ejt]"); if(b){ EJF.tab=b.getAttribute("data-ejt"); renderEvJobs(); } });
/* evaluations still running or waiting (and ones that failed today): scores only appear in the table below once a job finishes */
function renderEvJobs(){
  var isEv=function(j){ return j.kind==="eval"||j.kind==="judge"||/^bhaskera-(eval|judge)-/.test(String(j.name||"")); };
  var s=state||{}, rows=[], seen={};
  (s.jobs||[]).filter(isEv).forEach(function(j){ seen[j.id]=1; var wait=j.state==="PENDING";
    rows.push({id:j.id,name:jobLabel(j),kind:/judge/.test(j.kind+j.name)?"LLM judge":"Benchmark",st:wait?"queued":"running",label:wait?"Queued":"Running",
      det:wait?(j.reason?"Waiting: "+waitText(j.reason):"Waiting for nodes"):"Running for "+hms(j.elapsed_s||0)+(j.node_list?" on "+j.node_list:"")}); });
  (s.ended||[]).filter(isEv).forEach(function(j){ if(seen[j.id]||j.state==="COMPLETED") return; var c=j.state==="CANCELLED";
    rows.push({id:j.id,name:jobLabel(j),kind:/judge/.test(j.kind+j.name)?"LLM judge":"Benchmark",st:c?"cancelled":"failed",label:c?"Cancelled":"Failed",
      det:(c?"Cancelled":"Stopped with exit code "+String(j.exit_code||"").split(":")[0])+(j.elapsed_s?" after "+hms(j.elapsed_s):"")}); });
  $("#evjobsec").hidden=!rows.length; $("#ejtb").hidden=rows.length<=5&&!EJF.q&&EJF.tab==="all";
  var cnt={all:rows.length}; rows.forEach(function(r){ cnt[r.st]=(cnt[r.st]||0)+1; });
  $("#ej-sub").textContent=["running","queued","failed","cancelled"].filter(function(k){return cnt[k]}).map(function(k){return cnt[k]+" "+k}).join(", ");
  $("#ejtabs").innerHTML=[["all","All"],["running","Running"],["queued","Queued"],["failed","Failed"],["cancelled","Cancelled"]].map(function(t){ return '<button role="tab" data-ejt="'+t[0]+'" aria-selected="'+(EJF.tab===t[0])+'" class="'+(EJF.tab===t[0]?"on":"")+'">'+t[1]+'<span class="n">'+(cnt[t[0]]||0)+'</span></button>'; }).join("");
  var q=EJF.q.toLowerCase();
  rows=pageOf("ej",rows.filter(function(r){ return (EJF.tab==="all"||r.st===EJF.tab)&&(!q||(r.name+" "+r.id+" "+r.kind).toLowerCase().indexOf(q)>=0); }));
  $("#evjobs").innerHTML=(rows.length?"":'<tr><td colspan="5" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>')+rows.map(function(r){ return '<tr data-evjob="'+esc(r.id)+'" style="cursor:pointer" title="Open this job"><td><span class="st">'+stIcon(r.st)+r.label+'</span></td><td><b style="font-weight:500">'+esc(r.name)+'</b></td><td>'+r.kind+'</td><td class="muted ell" title="'+esc(r.det)+'">'+esc(r.det)+'</td>'+jidCell(r.id)+'</tr>'; }).join("");
}
document.addEventListener("click",function(e){ var t=e.target.closest&&e.target.closest("[data-evjob]"); if(!t||e.target.closest("[data-jcp],summary,details")) return; var id=Number(t.getAttribute("data-evjob")); go("home"); setTimeout(function(){ jselect(id); },0); });
/* two models from the start, so the comparison is never an empty box; after that the ticks are the user's */
var CMP_MAX=4, cmpTouched=false, EVQ="";
document.addEventListener("input",function(e){ if(e.target.id==="evq"){ EVQ=e.target.value; PG.ev=0; renderCompare(); } });
function testName(k){ return esc(k.replace(/_/g," ")); }
function setHtml(el,h){ if(el._h!==h){ el._h=h; el.innerHTML=h; } }     /* the page redraws every few seconds: leave what has not changed */
function renderCompare(){
  renderEvJobs();
  var runs=(state.runs||[]).filter(function(r){return r.lm_scores&&Object.keys(r.lm_scores).length}).sort(function(a,b){ return (b.started||0)-(a.started||0); });
  $("#evsec").hidden=!runs.length; $("#cmpempty").hidden=runs.length>0;
  if(!runs.length){ $("#cmpsec").hidden=true; return; }
  if(!cmpTouched) runs.forEach(function(r,i){ compareSelection[r.run_id]=i<2; });
  var reg={}; (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(v){ (reg[v.run_id]=reg[v.run_id]||[]).push(m.name+" v"+v.version); }); });
  var q=EVQ.toLowerCase(), base=function(r){ return String(r.model||"").split("/").filter(Boolean).pop()||""; };
  var hit=runs.filter(function(r){ return !q||(r.name+" "+base(r)+" "+(reg[r.run_id]||[]).join(" ")).toLowerCase().indexOf(q)>=0; });
  var one=function(x){ return x?'<span class="evn">'+evChange(x.d)+"</span>"+testName(x.k):'<span class="muted">–</span>'; };
  setHtml($("#evrows"),pageOf("ev",hit).map(function(r){ var st=evStats(r), rid=esc(r.run_id), sub=[base(r),(reg[r.run_id]||[]).join(", ")].filter(Boolean).join(" · ");
    return '<tr data-side="eval|'+rid+'"><td class="cb"><input type="checkbox" data-cmp="'+rid+'"'+(compareSelection[r.run_id]?" checked":"")+' aria-label="Compare '+esc(r.name)+'"></td><td><span class="two" style="font-weight:500">'+esc(r.name)+'</span>'+(sub?'<span class="sb" title="'+esc(sub)+'">'+esc(sub)+'</span>':'')+'</td><td class="num">'+st.n+'</td><td class="num">'+evChange(st.avg)+'</td><td class="ell">'+one(st.best)+'</td><td class="ell">'+one(st.worst)+'</td><td>'+(r.started?ago(r.started):"–")+'</td><td class="dact">'+rowActs([riaBtn("eye","Open the scores",'data-ropen="1"')],"",[])+'</td></tr>'; }).join("")||
    '<tr><td colspan="8" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>');
  sideMark(); if(RS&&RS.key.indexOf("eval|")===0) sideRefresh();
  var chosen=runs.filter(function(r){return compareSelection[r.run_id]});
  $("#evhint").textContent=chosen.length?chosen.length+" of up to "+CMP_MAX+" compared below":"Tick models to compare them";
  $("#cmpsec").hidden=!chosen.length; if(!chosen.length) return;
  var keys=[]; chosen.forEach(function(r){ Object.keys(r.lm_scores).forEach(function(k){ if(keys.indexOf(k)<0) keys.push(k); }); }); keys.sort();
  var pct=function(v){ return (100*v).toFixed(1); }, w=function(v){ return Math.max(0,Math.min(100,100*v)).toFixed(1)+"%"; };
  $("#cmpsec").style.setProperty("--cmpw",(200+chosen.length*230)+"px");
  setHtml($("#cmp"),'<div class="tw"><table><colgroup><col style="width:200px">'+chosen.map(function(){return "<col>"}).join("")+'</colgroup><thead><tr><th>Test</th>'+chosen.map(function(r){return '<th>'+esc(r.name)+'<small>'+(base(r)?"Base: "+esc(base(r)):"&nbsp;")+'</small></th>'}).join("")+'</tr></thead><tbody>'+
    keys.map(function(k){
      var best=-1; chosen.forEach(function(r){ var x=r.lm_scores[k]; if(x&&x.tuned!=null&&x.tuned>best) best=x.tuned; });
      return '<tr><td>'+testName(k)+'</td>'+chosen.map(function(r){ var x=r.lm_scores[k]||{}; if(x.tuned==null) return '<td class="muted">Not tested</td>';
        return '<td><div class="cbar" title="'+esc(r.name)+": "+pct(x.tuned)+(x.base!=null?", base "+pct(x.base):"")+'"><div class="t"><i style="width:'+w(x.tuned)+'"></i>'+(x.base!=null?'<u style="left:'+w(x.base)+'"></u>':'')+'</div><b'+(chosen.length>1&&x.tuned===best?' class="hi"':'')+'>'+pct(x.tuned)+'</b>'+(x.base!=null?evChange(x.tuned-x.base):'<span></span>')+'</div></td>'; }).join("")+'</tr>'; }).join("")+'</tbody></table></div>');
}
document.addEventListener("click", function(e){ var b=e.target.closest&&e.target.closest("[data-cmp]"); if(!b||!b.closest("#rpanel,#evrows")) return; closeRowMenus(); var id=b.getAttribute("data-cmp"), panel=!!b.closest("#rpanel");
  cmpTouched=true;
  if(!compareSelection[id]&&Object.keys(compareSelection).filter(function(k){return compareSelection[k]}).length>=CMP_MAX){ if(b.type==="checkbox") b.checked=false; toast("Up to "+CMP_MAX+" models at once. Untick one first."); return; }
  compareSelection[id]=!compareSelection[id]; renderCompare(); if(panel) evDetails(id,true); else { var n=document.querySelector('#evrows [data-cmp="'+CSS.escape(id)+'"]'); if(n) n.focus(); } });

/* ---- side panel ---- */
function renderSide(){
  var s=state||{}, d=JS.gpus||{}, gp={}; ((d.partitions)||[]).forEach(function(p){ gp[p.partition]=p; });
  var slots={}; (s.partitions||[]).forEach(function(p){ slots[p.partition]=p; });
  var names=Object.keys(gp).filter(function(n){return gp[n].up}); Object.keys(slots).forEach(function(n){ if(names.indexOf(n)<0&&slots[n].max_submitted!=null) names.push(n); });
  names.sort(function(a,b){ return ((gp[a]||{}).min_nodes||1e9)-((gp[b]||{}).min_nodes||1e9)||a.localeCompare(b); });   /* smallest jobs first */
  var bad=s.bad_nodes||[], gpn=0, free=0, gpus=0, fnodes=0, name="";
  names.forEach(function(n){ var g=gp[n]; if(!g) return; if(g.gpus>gpus){ gpus=g.gpus; free=g.free_gpus; fnodes=g.free_nodes; } gpn=Math.max(gpn,g.gpus_per_node||0); name=name||g.gpu_name||""; });   /* partitions share nodes: the largest one is the cluster */
  var mine=jrows().filter(function(r){return r.st==="running"||r.st==="serving"}).reduce(function(a,r){return a+(r.nodes||0)},0)*(gpn||0);
  var tile=function(k,v,sub){ return '<div class="sumtile"><span class="k">'+esc(k)+'</span><span class="v">'+v+'</span><span class="s">'+esc(sub)+'</span></div>'; };
  $("#clstats").innerHTML=(d.partitions?tile("GPUs free now",free.toLocaleString()+' <small>of '+gpus.toLocaleString()+'</small>',(name?name+" · ":"")+(gpn?gpn+" per node":"")):"")+
    (d.partitions?tile("Free nodes",fnodes.toLocaleString(),"Idle now"):"")+
    tile("GPUs your jobs use",String(mine),mine?"Running jobs and endpoints":"Nothing of yours is running")+
    tile("Faulty nodes",String(bad.length),bad.length?"Skipped by new jobs":"Every node passed its check");
  if(!names.length){ $("#cluster").innerHTML='<div class="hempty">'+(d.partitions?"No GPU partition found.":"Updating…")+'</div>'; }
  else $("#cluster").innerHTML='<table class="htable"><thead><tr><th>Partition</th><th class="num">Job size</th><th class="num">Time limit</th><th>Free nodes</th><th>Your jobs</th><th>Start now</th></tr></thead><tbody>'+names.map(function(n){
    var g=gp[n], l=slots[n]||{}, tot=g?g.free_nodes+(g.reserved_nodes||0)+g.busy_nodes+g.down_nodes:0;
    var bar=g?'<div class="clbar" title="'+g.free_nodes+' idle · '+(g.reserved_nodes||0)+' reserved · '+g.busy_nodes+' busy · '+g.down_nodes+' down"><i class="f" style="width:'+(100*g.free_nodes/Math.max(1,tot))+'%"></i><i class="b" style="width:'+(100*g.busy_nodes/Math.max(1,tot))+'%"></i><i class="d" style="width:'+(100*g.down_nodes/Math.max(1,tot))+'%"></i></div>':"";
    var runFull=l.max_running!=null&&l.running>=l.max_running, subFull=l.max_submitted!=null&&l.submitted>=l.max_submitted, verdict;
    if(subFull) verdict='<span class="muted">Your submitted slots are full</span>';
    else if(runFull) verdict='<span class="muted">Queues: your running slots are full</span>';
    else if(g&&g.max_nodes&&g.free_nodes<(g.min_nodes||1)) verdict='<span class="muted">Waits: '+(g.min_nodes||1)+' nodes needed, '+g.free_nodes+' free</span>';
    else if(g&&g.free_nodes>0){ var up=g.max_nodes?Math.min(g.free_nodes,g.max_nodes):g.free_nodes; verdict='<b style="color:var(--ok)">'+(g.min_nodes>1?g.min_nodes+"–":"Up to ")+up+' node'+(up>1?"s":"")+' now</b>'; }
    else verdict='<span class="muted">Waits in the queue</span>';
    var jobs=l.max_submitted!=null?l.running+(l.max_running!=null?' of '+l.max_running:'')+' running · '+l.submitted+' of '+l.max_submitted+' submitted':'<span class="muted">–</span>';
    var size=g&&g.max_nodes?(g.min_nodes>1?g.min_nodes+"–"+g.max_nodes:"1–"+g.max_nodes)+" nodes":"–";
    return '<tr><td><b>'+esc(n)+'</b></td><td class="num">'+size+'</td><td class="num">'+(l.max_hours?l.max_hours+" h":"–")+'</td>'+
      '<td>'+(g?'<div style="display:flex;align-items:center;gap:10px"><span style="min-width:72px">'+g.free_nodes+' <span class="muted">of '+tot+'</span></span>'+bar+'</div>':'<span class="muted">–</span>')+'</td>'+
      '<td>'+jobs+'</td><td>'+verdict+'</td></tr>'; }).join("")+'</tbody></table>';
  $("#clnote").textContent=d.partitions?"Free means idle now; it can change by the time a job is submitted":"";
  $("#clbad").innerHTML=bad.length?'<table class="htable"><thead><tr><th>Node</th><th>Found</th><th>Problem</th></tr></thead><tbody>'+bad.map(function(b){
    return '<tr><td class="mono">'+esc(b.host)+'</td><td class="muted" style="white-space:nowrap">'+ago(b.since)+'</td><td style="white-space:normal;line-height:20px">'+esc(b.reason)+'</td></tr>'; }).join("")+'</tbody></table>':
    '<div class="hempty">None. Every job checks its nodes before it starts and remembers any that fail.</div>';
}

/* ---- page ---- */
function render(){
  var s=state; if(!s) return;
  GPN = s.gpus_per_node || null;
  $("#avatar").textContent=(s.user||"?").charAt(0).toUpperCase(); $("#who").setAttribute("aria-label","Account "+(s.user||""));
  setTitle();
  renderMenus(); renderJobsPage(); renderRuns(); renderCompare(); renderModels(); renderSide(); renderChat();
  if($("#foot")) $("#foot").innerHTML='ExaAI '+esc(s.version||"")+', built on Bhaskera · <a href="'+esc(safe(s.docs_url)||"#")+'" target="_blank" rel="noopener">documentation</a> · <a href="'+GITHUB+'" target="_blank" rel="noopener">source</a> · \u00a9 2026 C-DAC'+(s.workdir?' · run folder <span class="mono">'+esc(s.workdir)+'</span>':'');
}
function clock(){
  var dot=$("#dot"), el=$("#updated");
  if(!lastOk||!dot||!el){ return; }
  var age=Math.round((Date.now()-lastOk)/1000);
  dot.classList.toggle("stale", age>30);
  el.title = age>30 ? "The page lost its connection and is retrying." : ""; el.textContent = age>30 ? "reconnecting …" : (age<3 ? "live" : "updated "+age+" s ago");
}
var seenJobs=null;
/* A job that has left the queue may have made something the forms offer (prepared data, checkpoints, a trained run): fetch the
   form options again at once, so the new data is in the suggestions without reopening the page. */
/* A desktop notification when one of your jobs ends, if the browser allows it. The page asks once, on your first click. */
function notifyEnd(id,name,s,late){
  if(!("Notification" in window)||Notification.permission!=="granted") return;
  try{ if(localStorage.getItem("exaai.notify")==="off") return; }catch(x){}
  var e=((s&&s.ended)||[]).find(function(j){ return String(j.id)===String(id); }), st=e?e.state:"";
  if(!e&&!late){ setTimeout(function(){ notifyEnd(id,name,state,true); },35000); return; }   /* Slurm's history lags the queue by up to half a minute */
  var how=st==="COMPLETED"?"finished":st==="FAILED"||st==="NODE_FAIL"||st==="OUT_OF_MEMORY"?"failed":st==="TIMEOUT"?"hit its time limit":st.indexOf("CANCEL")===0?"was cancelled":"ended";
  try{ var n=new Notification("Job #"+id+" "+how,{body:(name||"")+(e&&e.reason?"\n"+e.reason:""),tag:"exaai-job-"+id});
    n.onclick=function(){ window.focus(); go("home"); n.close(); }; }catch(x){}
}
document.addEventListener("click",function ask(){ document.removeEventListener("click",ask,true);
  try{ if("Notification" in window&&Notification.permission==="default"&&!localStorage.getItem("exaai.notifyAsked")){ localStorage.setItem("exaai.notifyAsked","1"); Notification.requestPermission(); } }catch(x){} },true);
function jobsEnded(s){
  var now={}; ((s&&s.jobs)||[]).forEach(function(j){ now[j.id]=j.name||""; });
  var gone=seenJobs?Object.keys(seenJobs).filter(function(id){ return !(id in now); }):[], prev=seenJobs; seenJobs=now;
  if(!gone.length) return;
  gone.forEach(function(id){ notifyEnd(id,prev[id],s); });
  fetch("api/launch?fresh=1",{cache:"no-store",headers:{"X-Requested-With":"bhaskera"}}).then(function(r){ return r.json(); }).then(function(o){
    pathOpts=o; regModels=o.models||regModels;
    if($("#startbox").open&&launchForm.opts){ launchForm.opts=o; if(launchForm.kind==="recipe") renderStart(); }
    renderMenus(); renderData();
    gone.forEach(function(id){ if(/tokeniz/i.test(prev[id])) toast("Tokenizing finished (job #"+id+"). The data is now in the training data list of New training job.",{ms:9000}); });
  }).catch(function(){});
}
function keep(k,v){ try{ sessionStorage.setItem("exa-"+k,JSON.stringify(v)); }catch(e){} }
function kept(k){ try{ return JSON.parse(sessionStorage.getItem("exa-"+k)||"null"); }catch(e){ return null; } }
function refresh(){
  fetch("api/state",{cache:"no-store"}).then(function(r){ if(!r.ok) throw new Error(r.status); return r.json(); })
    .then(function(s){ state=s; lastOk=Date.now(); render(); clock(); jobsEnded(s); keep("state",s); })
    .catch(function(){ clock(); });
}
$("#q").addEventListener("input", function(e){ query=e.target.value; PG.r=0; if(state) renderRuns(); });
$("#filter").addEventListener("click", function(e){
  var b=e.target.closest("button"); if(!b) return; filter=b.getAttribute("data-f"); PG.r=0;
  Array.prototype.forEach.call(this.querySelectorAll("button"), function(x){ x.setAttribute("aria-pressed", x===b ? "true":"false"); x.classList.toggle("on", x===b); });
  if(state) renderRuns();
});

/* ---- log window ---- */
document.addEventListener("click",function(e){
  if(!e.target.closest("#copypath")) return;
  var t=$("#logfile").textContent.split("  (errors:")[0];
  (navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(function(){ e.target.textContent="Copied"; setTimeout(function(){ e.target.textContent="Copy path"; },1500); })
    .catch(function(){ var r=document.createRange(); r.selectNodeContents($("#logfile")); var sel=getSelection(); sel.removeAllRanges(); sel.addRange(r); });
});
function loadLog(){
  if(!logJob) return;
  fetch("api/log?job="+encodeURIComponent(logJob)+"&lines=400",{cache:"no-store"}).then(function(r){return r.json()}).then(function(d){
    var box=$("#logtext");
    if(d.error){ box.textContent=d.error; return; }
    box.textContent=d.lines.join("\n");
    $("#logmeta").textContent=d.lines.length+" lines, newest at the bottom";
    if(d.path){ $("#logfile").textContent=d.path+(d.err_path&&d.err_path!==d.path?"  (errors: "+d.err_path+")":""); $("#logpath").hidden=false; } else $("#logpath").hidden=true;
    if($("#follow").checked) box.scrollTop=box.scrollHeight;
  }).catch(function(){ $("#logmeta").textContent="could not load the log"; });
}
document.addEventListener("click", function(e){        /* "Open the chat" of an endpoint: the chat of that endpoint, on the Serve page */
  var c=e.target.closest("[data-chat]"); if(!c) return;
  e.preventDefault(); chat.job=c.getAttribute("data-chat"); chat.open=true; renderChat(); go("serve","#chat-live");
});
document.addEventListener("click", function(e){
  var b=e.target.closest("[data-log]"); if(!b) return;
  logJob=b.getAttribute("data-log"); $("#logtitle").textContent="Log of "+b.getAttribute("data-name")+" (#"+logJob+")";
  $("#logtext").textContent="loading…"; $("#logbox").showModal(); loadLog();
  clearInterval(logTimer); logTimer=setInterval(loadLog,5000);
});
function closeLog(){ clearInterval(logTimer); logJob=null; if($("#logbox").open) $("#logbox").close(); }
$("#closelog").addEventListener("click", closeLog);
$("#logbox").addEventListener("close", function(){ clearInterval(logTimer); logJob=null; });
$("#copylog").addEventListener("click", function(){
  var t=$("#logtext").textContent, b=this;
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(function(){ b.textContent="Copied"; setTimeout(function(){b.textContent="Copy"},1500); }).catch(function(){});
});

/* ---- chat with a tuned model ---- */
var chat = {job:null, open:false, messages:[], busy:false, ctrls:[], mode:"tuned", media:[], pending:[], with:{}, autoWith:{}, cmpPick:"", withHtml:null};
function serverLabel(j){ return (j.serve.model||j.name)+(j.serve.adapter?" + "+j.serve.adapter:"")+" · #"+j.id; }
function stopAll(){ chat.ctrls.forEach(function(c){ c.abort(); }); chat.ctrls=[]; }
var MEDIA_LIMIT={image:12,audio:25,video:48}, MEDIA_TOTAL=56;       // MB, as the chat server checks them
function mediaKind(f){ var t=(f.type||"").split("/")[0]; return t==="image"||t==="video"||t==="audio" ? t : ""; }
function renderAttached(){
  var box=$("#chat-files"); box.hidden=!chat.pending.length;
  box.innerHTML=chat.pending.map(function(a,i){
    return '<span class="att">'+(a.kind==="image"?'<img src="'+esc(a.data)+'" alt="">':'')+esc(a.kind)+': '+esc(a.name)+' <button type="button" data-rm="'+i+'" aria-label="Remove">&times;</button></span>';
  }).join("");
}
function attachFiles(files){
  var total=chat.pending.reduce(function(s,a){return s+a.size},0), errs=[];
  var reads=Array.prototype.map.call(files, function(f){
    var kind=mediaKind(f);
    if(!kind||chat.media.indexOf(kind)<0){ errs.push(f.name+": this model reads "+(chat.media.join(", ")||"text only")); return null; }
    if(f.size>MEDIA_LIMIT[kind]*1048576){ errs.push(f.name+" is larger than "+MEDIA_LIMIT[kind]+" MB"); return null; }
    if((total+=f.size)>MEDIA_TOTAL*1048576){ errs.push("the files add up to more than "+MEDIA_TOTAL+" MB"); return null; }
    return new Promise(function(ok){ var r=new FileReader(); r.onload=function(){ ok({kind:kind,name:f.name,size:f.size,data:r.result}); }; r.onerror=function(){ ok(null); }; r.readAsDataURL(f); });
  }).filter(Boolean);
  Promise.all(reads).then(function(got){ got.forEach(function(a){ if(a) chat.pending.push(a); }); renderAttached(); if(errs.length) toast(errs.join(". ")); });
}
function chatJobs(){ return serveJobs().filter(function(j){ return !j.share; }); }        /* a model shared with API keys is used through the gateway, not here */
function shareLink(cls){ return '<button type="button" class="'+cls+'" data-toaccess="1">API access'+ic("ext")+'</button>'; }
document.addEventListener("click",function(e){ if(e.target.closest&&e.target.closest("[data-toaccess]")) go("access"); });
function serveJobs(){ return (state.jobs||[]).filter(function(j){return j.kind==="serve"&&(j.state==="RUNNING"||j.state==="COMPLETING")}); }
function copyCmd(text,btn){
  var done=function(){ var o=btn.textContent; btn.textContent="Copied"; setTimeout(function(){btn.textContent=o},1500); };
  (navigator.clipboard?navigator.clipboard.writeText(text):Promise.reject()).then(done).catch(function(){ window.prompt("Copy this command:",text); });
}
/* the Inference page under the chat: endpoints of the last day, and the models that can be deployed now */
var ENGINES={vllm:"vLLM",ray:"Ray Serve",transformers:"Transformers"};
var DPF={q:"",tab:"all"}, RDF={q:"",tab:"all"};
document.addEventListener("input",function(e){ if(e.target.id==="depq"){ DPF.q=e.target.value; PG.dep=0; renderDeploy(); } else if(e.target.id==="readyq"){ RDF.q=e.target.value; PG.ready=0; renderDeploy(); } });
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#deptabs [data-dept],#readytabs [data-rdyt]"); if(!b) return; if(b.hasAttribute("data-dept")){ DPF.tab=b.getAttribute("data-dept"); PG.dep=0; } else { RDF.tab=b.getAttribute("data-rdyt"); PG.ready=0; } renderDeploy(); });
function renderDeploy(){
  var eps=jrows().filter(function(r){ return r.k==="serve"; }).map(function(r){ return r.st==="serving"&&!(r.j.serve&&r.j.serve.ready)?Object.assign({},r,{st:"running"}):r; }).sort(function(a,b){ return b.id-a.id; });   /* up, but still loading its model */
  $("#depsec").hidden=!eps.length;
  var dc={all:eps.length}; eps.forEach(function(r){ dc[r.st]=(dc[r.st]||0)+1; });
  $("#deptabs").innerHTML=[["all","All"],["serving","Serving"],["running","Loading"],["queued","Queued"],["completed","Completed"],["failed","Failed"],["cancelled","Cancelled"]].filter(function(t){ return t[0]==="all"||dc[t[0]]; }).map(function(t){ return '<button role="tab" data-dept="'+t[0]+'" aria-selected="'+(DPF.tab===t[0])+'" class="'+(DPF.tab===t[0]?"on":"")+'">'+t[1]+'<span class="n">'+(dc[t[0]]||0)+'</span></button>'; }).join("");
  var dq=DPF.q.toLowerCase();
  eps=eps.filter(function(r){ var sv=(r.j&&r.j.serve)||{}; return (DPF.tab==="all"||r.st===DPF.tab)&&(!dq||(String(sv.model||"")+" "+((r.run&&r.run.name)||r.name)+" "+r.id).toLowerCase().indexOf(dq)>=0); });
  if(!eps.length&&dc.all) $("#deprows").innerHTML='<tr><td colspan="6" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>'; else
  $("#deprows").innerHTML=pageOf("dep",eps).map(function(r){ var sv=(r.j&&r.j.serve)||{};
    var model=sv.model||((r.run&&r.run.name)||r.name);
    var t=r.secs!=null?(r.ended||r.st==="queued"?hms(r.secs):liveHms(r.secs,r.j&&r.j.limit_s)):"–";
    return '<tr data-dep="'+r.id+'"><td>'+(r.st==="running"?'<span class="st">'+stIcon("queued")+'Loading</span>':stTag(r.st))+'</td><td><b style="font-weight:500">'+esc(String(model).split("/").filter(Boolean).pop()||model)+'</b>'+(sv.adapter||sv.engine||(r.j&&r.j.share)?'<span class="sb">'+esc([sv.adapter,ENGINES[sv.engine]||sv.engine,r.j&&r.j.share?"API keys: "+r.j.share:""].filter(Boolean).join(" · "))+'</span>':'')+'</td><td class="muted">'+esc((r.part||"")+(r.nodes?" · "+r.nodes+(r.nodes>1?" nodes":" node"):""))+'</td><td class="num">'+t+'</td>'+jidCell(r.id)+'<td class="dact">'+rowActs((r.st!=="serving"?[]:r.j.share?[riaBtn("key","API access",'data-toaccess="1"')]:[riaBtn("chat","Open chat",'data-chat="'+r.id+'"')]).concat([riaBtn("eye","Open the job",'data-depopen="1"')]),"dep|"+r.id,/failed|cancelled|completed/.test(r.st)?['<button class="btn small" type="button" data-restart="'+r.id+'" title="Start the same endpoint again: same model, settings, partition and time limit.">Restart</button>']:[])+'</td></tr>'; }).join("");
  var ready=[];
  (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(v){ ready.push({t:Number(v.created||0)/1000||0,name:m.name,k:"adapter",n:m.name+" "+(v.run_name||""),h:'<tr data-side="model|'+esc(m.name)+'|'+esc(v.version)+'"><td><b style="font-weight:500">'+esc(m.name)+'</b> <span class="muted">v'+esc(v.version)+'</span></td><td class="muted">Trained'+(v.run_name?" in "+esc(v.run_name):"")+(v.eval_loss?" · eval loss "+esc(v.eval_loss):"")+'</td><td class="muted">–</td><td class="dact">'+rowActs([riaBtn("eye","Open details",'data-ropen="1"'),riaBtn("deploy","Start inference",'data-open="serve" data-run="'+esc(v.run_id)+'"')],"",[])+'</td></tr>'}); }); });
  ((pathOpts&&pathOpts.model_dirs)||[]).forEach(function(m){ ready.push({t:m.date||0,name:m.name,k:m.source==="merged"?"full":(m.source==="folder"||m.source==="upload")?"added":"downloaded",n:m.name+" "+(m.base||"")+" "+(m.repo||""),h:'<tr data-side="mdir|'+esc(m.path)+'"><td><b style="font-weight:500">'+esc(m.name)+'</b></td><td class="muted">'+(m.source==="merged"?"Full model"+(m.base?" from "+esc(m.base):""):m.source==="folder"?"Added folder":m.source==="upload"?"Uploaded":"Hugging Face · "+esc(m.repo||""))+'</td><td class="muted">'+(m.date?ago(m.date):"–")+'</td><td class="dact">'+rowActs([riaBtn("eye","Open details",'data-ropen="1"'),riaBtn("deploy","Start inference",'data-dep-path="'+esc(m.path)+'"')],"",[])+'</td></tr>'}); });
  $("#readysec").hidden=!ready.length;
  var rc={all:ready.length}; ready.forEach(function(x){ rc[x.k]=(rc[x.k]||0)+1; });
  $("#readytabs").innerHTML=[["all","All"],["adapter","Trained adapters"],["full","Full models"],["downloaded","Downloaded"],["added","Added"]].filter(function(t){ return t[0]==="all"||rc[t[0]]; }).map(function(t){ return '<button role="tab" data-rdyt="'+t[0]+'" aria-selected="'+(RDF.tab===t[0])+'" class="'+(RDF.tab===t[0]?"on":"")+'">'+t[1]+'<span class="n">'+(rc[t[0]]||0)+'</span></button>'; }).join("");
  var rq=RDF.q.toLowerCase();
  ready=ready.filter(function(x){ return (RDF.tab==="all"||x.k===RDF.tab)&&(!rq||x.n.toLowerCase().indexOf(rq)>=0); });
  if(!ready.length&&rc.all){ $("#readyrows").innerHTML='<tr><td colspan="4" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>'; return; }
  $("#readyrows").innerHTML=pageOf("ready",ready).map(function(x){ return x.h; }).join(""); sideMark();
}
document.addEventListener("click",function(e){
  var t=e.target, b;
  if(!t.closest) return;
  if((b=t.closest("#readyrows [data-open]"))){ launchForm.hours=""; openStart("serve",b.getAttribute("data-run")); return; }
  if((b=t.closest("#readyrows [data-dep-path]"))){ launchForm.hours=""; launchForm.pick="m:"+b.getAttribute("data-dep-path"); launchForm.run=null; openStart("serve"); return; }
  if(t.closest("#deprows [data-chat],#deprows [data-toaccess],#deprows [data-restart],#deprows [data-jcp],#deprows summary,#deprows details")&&!t.closest("[data-depopen]")) return;
  if((b=t.closest("#deprows tr[data-dep]"))){ go("home"); jselect(Number(b.getAttribute("data-dep"))); }
});
/* ---- API access: people, their keys and limits, the shared models and the gateway (api/share) ---- */
var AC=null, ACF={q:"",tab:"app"}, ACARM={k:"",until:0}, ACD=null, ACBUSY=false;
function acApi(form){ return api("api/share",form?{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(form)}:{cache:"no-store"}); }
function acLoad(){ return acApi().then(function(r){ if(r.ok){ AC=r.j; renderAccess(); } }).catch(function(){}); }
function acShown(){ return routeName()==="access"; }
setInterval(function(){ if(acShown()&&!document.hidden) acLoad(); },8000);
window.addEventListener("xroute",function(){ if(acShown()) acLoad(); });
function acDate(t){ var d=new Date(t*1000); return vDay(d)+(d.getFullYear()!==new Date().getFullYear()?", "+d.getFullYear():""); }
function acTokens(u){ return (u.in||0)+(u.out||0); }
function acPerson(n){ return ((AC&&AC.people)||[]).filter(function(p){ return p.name===n; })[0]; }
function acSt(ok,label){ return '<span class="st">'+stIcon(ok)+esc(label)+'</span>'; }
function acLive(p){ return p.keys.filter(function(k){ return !k.state; }); }
function acDaysLeft(k){ return k.expires?Math.ceil((k.expires-Date.now()/1000)/86400):null; }
function acArm(k,label,attrs,cls){ var on=ACARM.k===k&&Date.now()<ACARM.until; return '<button type="button" class="'+cls+(on?" confirm":"")+'" data-acarm="'+esc(k)+'" '+attrs+'>'+(on?confirmText(label):label)+'</button>'; }
function acBase(){ var g=AC&&AC.gateway; return g?(g.tls?"https":"http")+"://"+(g.private?"127.0.0.1":g.node)+":"+g.port+"/v1":"http://127.0.0.1:8443/v1"; }
function renderAccess(){
  if(!AC||!acShown()) return; var g=AC.gateway, today=AC.days.length?AC.days[AC.days.length-1]:{requests:0,in:0,out:0,errors:0}, people=AC.people;
  var gb=$("#ac-gwb"), arm=!!g&&!ACBUSY&&ACARM.k==="gw"&&Date.now()<ACARM.until;
  $("#acbar").hidden=false; $("#acbar").classList.toggle("off",!g); $("#ac-gwi").innerHTML=stIcon(g?"running":"cancelled");
  $("#ac-gw").textContent=g?"Gateway is running":"Gateway is stopped";
  $("#ac-gw-s").textContent=!g?"API keys do not work until you start it.":(g.private?"Only programs on "+g.node+" can connect, at ":"Other machines can connect, at ")+acBase()+(g.here||g.stops?"":". Stop it from "+g.node+".");
  gb.hidden=!!g&&!g.here&&!g.stops; gb.disabled=ACBUSY; gb.className=(g?"btn":"xbtn")+(arm?" confirm":"");
  gb.textContent=ACBUSY?"Working …":!g?"Start gateway":arm?"Confirm stop":"Stop gateway";
  var servers=AC.models.reduce(function(a,m){ return a+m.servers.length; },0);
  $("#ac-m").textContent=AC.models.length; $("#ac-m-s").textContent=servers?servers+(servers===1?" chat server":" chat servers"):"None running";
  $("#ac-r").textContent=big(today.requests); $("#ac-r-s").textContent=today.errors?today.errors+" failed":today.requests?"None failed":"No requests yet";
  $("#ac-t").textContent=big(acTokens(today)); $("#ac-t-s").textContent=big(today.in)+" question, "+big(today.out)+" answer";
  /* people */
  $("#aptb").hidden=people.length<2; var q=ACF.q.toLowerCase();
  var list=people.filter(function(p){ return !q||(p.name+" "+p.keys.map(function(k){ return k.label+" "+k.id+" "+k.hint; }).join(" ")).toLowerCase().indexOf(q)>=0; });
  if(!people.length) $("#aprows").innerHTML='<tr class="nohit"><td colspan="7" class="xempty"><b>Nobody has access yet</b>Use Add person to give someone an API key. The models are private until then.</td></tr>', $("#pg-ap").innerHTML="";
  else if(!list.length) $("#aprows").innerHTML='<tr class="nohit"><td colspan="7" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>', $("#pg-ap").innerHTML="";
  else $("#aprows").innerHTML=pageOf("ap",list).map(function(p){ var live=acLive(p), soon=live.map(acDaysLeft).filter(function(d){ return d!=null&&d<=14; }).sort(function(a,b){ return a-b; })[0];
    return '<tr data-side="person|'+esc(p.name)+'"><td><b style="font-weight:500">'+esc(p.name)+'</b></td><td>'+(!p.enabled?acSt("cancelled","Off"):live.length?acSt("running","On"):acSt("failed","No key"))+'</td><td>'+live.length+(soon!=null?'<span class="sb">one expires in '+soon+(soon===1?" day":" days")+'</span>':'')+'</td><td class="muted" title="'+esc(p.models.join(", "))+'">'+esc(p.models.join(", ")||"All")+'</td><td class="num">'+big(p.today.requests||0)+'</td><td class="num">'+big(p.today.tokens||0)+(p.limits.tokens_per_day?'<span class="sb">of '+big(p.limits.tokens_per_day)+'</span>':'')+'</td><td class="dact">'+rowActs([riaBtn("eye","Open details",'data-ropen="1"')],"",[])+'</td></tr>'; }).join("");
  /* shared models */
  $("#asrows").innerHTML=AC.models.length?AC.models.map(function(m){ return m.servers.map(function(s,i){
      var st=s.up===true?acSt("running","Ready"):s.up===false?acSt("failed","Not answering"):acSt("queued",g?"Checking":"Gateway off");
      return '<tr'+(/^\d+$/.test(s.job)?' data-acjob="'+esc(s.job)+'"':"")+'><td>'+(i?'<span class="muted">'+esc(m.name)+'</span>':'<b style="font-weight:500">'+esc(m.name)+'</b>')+'</td><td>'+st+'</td><td>'+esc(s.model||"–")+'<span class="sb">'+esc([s.adapter,ENGINES[s.engine]||s.engine,s.context?big(s.context)+" tokens of context":""].filter(Boolean).join(" · "))+'</span></td><td class="num">'+(s.active||0)+'</td><td class="muted">'+(s.ends?acEnds(s.ends):"–")+'</td>'+(/^\d+$/.test(s.job)?jidCell(s.job):'<td class="muted">'+esc(s.node)+'</td>')+'</tr>'; }).join(""); }).join("")
    :'<tr class="nohit"><td colspan="6" class="xempty"><b>No model is shared</b>Use Share a model to start one under a name. Start it twice to serve more people.</td></tr>';
  var mixed=AC.models.filter(function(m){ return m.mixed; }), w=$("#acwarn"); if(w) w.remove();
  if(mixed.length) document.querySelector('.view[data-view=access] .ackpi').insertAdjacentHTML("afterend",'<div class="acwarn" id="acwarn" role="alert">'+esc(mixed.map(function(m){ return m.name; }).join(", "))+' is answered by different models. Stop one of them, or give it another name.</div>');
  /* changes */
  $("#acchg").hidden=!AC.changes.length;
  $("#agrows").innerHTML=pageOf("ag",AC.changes).map(function(c){ return '<tr><td class="muted" title="'+esc(new Date(c.t*1000).toLocaleString())+'">'+ago(c.t)+'</td><td>'+esc(c.by)+'</td><td>'+esc(c.action.charAt(0).toUpperCase()+c.action.slice(1))+'</td><td class="muted" title="'+esc(acChange(c))+'">'+esc(acChange(c))+'</td></tr>'; }).join("");
  acConnect(); drawUse(); if(RS&&RS.key.indexOf("person|")===0&&!RS.editing){ var n=RS.key.slice(7); if(acPerson(n)) personDetails(n,true); else sideClose(); } else sideMark();
}
function acEnds(t){ var s=t-Date.now()/1000; return s<=0?"now":s<5400?"in "+Math.max(1,Math.round(s/60))+" min":s<172800?"in "+Math.round(s/3600)+" h":acDate(t); }
var ACW={user:"",key:"",new_key:"new key",label:"label",models:"models",networks:"from",rpm:"requests a minute",tpm:"tokens a minute",tokens_per_day:"tokens a day",concurrent:"at the same time",grace_hours:"hours of overlap",enabled:""};
function acChange(c){ return Object.keys(c).filter(function(k){ return ["t","by","action"].indexOf(k)<0; }).map(function(k){ var v=c[k];
  if(k==="enabled") return v?"switched on":"switched off"; if(Array.isArray(v)) v=v.join(", ")||"all"; if(v===0&&/rpm|tpm|tokens|concurrent/.test(k)) v="no limit on"; return /rpm|tpm|tokens|concurrent|grace/.test(k)?v+" "+ACW[k]:(ACW[k]?ACW[k]+" ":"")+v; }).join(" · "); }
function acConnect(){
  var m=(AC.models[0]||{}).name||"<shared name>", b=acBase(), g=AC.gateway, t=ACF.tab;
  $("#actabs").innerHTML=[["app","Any app"],["py","Python"],["curl","curl"]].map(function(x){ return '<button role="tab" data-actab="'+x[0]+'" aria-selected="'+(t===x[0])+'" class="'+(t===x[0]?"on":"")+'">'+x[1]+'</button>'; }).join("");
  var code=t==="py"?'import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="'+b+'",\n                api_key=os.environ["EXAAI_API_KEY"])\nanswer = client.chat.completions.create(\n    model="'+m+'",\n    messages=[{"role": "user", "content": "Hello"}])\nprint(answer.choices[0].message.content)'
    :'curl '+b+'/chat/completions \\\n  -H "Authorization: Bearer $EXAAI_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d \'{"model": "'+m+'", "messages": [{"role": "user", "content": "Hello"}]}\'';
  var h=t==="app"?'<dl><dt>Address</dt><dd class="mono">'+esc(b)+'</dd><dt>API key</dt><dd>The key you gave the person</dd><dt>Model</dt><dd class="mono">'+(AC.models.map(function(x){ return esc(x.name); }).join("<br>")||esc(m))+'</dd></dl><p>Works with programs that accept an OpenAI address and key.</p>':'<pre>'+esc(code)+'</pre><button type="button" class="btn small accopy" data-accopy="1">Copy</button>';
  if(!g) h+='<p>The gateway is stopped. Start it to use this address.</p>'; else if(g.private) h+='<p>This address works only on '+esc(g.node)+'. On your laptop, use <span class="mono">'+(g.tls?"https":"http")+'://localhost:8443/v1</span> while the dashboard tunnel is open. If it does not connect, run <span class="mono">bhaskera-dashboard ray --info</span> for the current tunnel command. Opening it to others needs a certificate: see Sharing a model in the documentation.</p>';
  if($("#acconn")._h!==h){ $("#acconn").innerHTML=h; $("#acconn")._h=h; $("#acconn")._code=code; }
}
function drawUse(){
  var el=$("#v-use"); if(!el||!el.clientWidth||!AC) return; var days=AC.days, total=days.reduce(function(a,x){ return a+acTokens(x); },0);
  $("#v-use-n").innerHTML=big(total)+'<small>tokens</small>';
  if(!total){ el.innerHTML='<div class="empty">No requests in the last 30 days.</div>'; el.onmousemove=null; return; }
  var W=el.clientWidth-48, H=vH(el), L=44, B=22, T=8, pw=W-L, ph=H-B-T, max=vNice(Math.max.apply(null,days.map(acTokens))), n=days.length, band=pw/n, bw=Math.max(2,Math.min(16,band-2)), y=function(v){ return T+ph-ph*v/max; };
  var dt=function(x){ var p=x.day.split("-"); return new Date(+p[0],p[1]-1,+p[2]); };
  el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'" height="'+H+'" role="img" aria-label="Tokens per day over the last 30 days, '+big(total)+' in all">'+[0,max/2,max].map(function(v){ return '<line class="grid" x1="'+L+'" x2="'+W+'" y1="'+y(v)+'" y2="'+y(v)+'"/><text class="axis" x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+big(v)+'</text>'; }).join("")+
    days.map(function(x,i){ var v=acTokens(x), cx=L+band*i+band/2; return '<g data-i="'+i+'"><rect class="hit" x="'+(L+band*i)+'" y="'+T+'" width="'+band+'" height="'+ph+'"/>'+(v?'<path class="bar" d="'+vBarPath(cx-bw/2,y(v),bw,ph*v/max)+'"/>':'')+'</g>'; }).join("")+
    days.map(function(x,i){ return (i%7===2||i===n-1)?'<text class="axis" x="'+(L+band*i+band/2)+'" y="'+(H-4)+'" text-anchor="middle">'+(i===n-1?"Today":vDay(dt(x)))+'</text>':''; }).join("")+'</svg>'+
    '<table class="vh"><caption>Tokens per day</caption><tr><th>Day</th><th>Requests</th><th>Question tokens</th><th>Answer tokens</th></tr>'+days.filter(function(x){ return x.requests; }).map(function(x){ return '<tr><td>'+vDay(dt(x))+'</td><td>'+x.requests+'</td><td>'+x.in+'</td><td>'+x.out+'</td></tr>'; }).join("")+'</table>';
  el.onmousemove=function(e){ var gg=e.target.closest&&e.target.closest("g[data-i]"), card=el.closest(".vcard"); el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); });
    if(!gg){ vTip(card,null); return; } gg.classList.add("on"); var x=days[+gg.getAttribute("data-i")], rc=card.getBoundingClientRect(), br=gg.getBoundingClientRect();
    vTip(card,'<b>'+vDay(dt(x))+'</b><br>'+big(acTokens(x))+' tokens<br><span>'+x.requests+(x.requests===1?" request":" requests")+' · '+big(x.in)+' question · '+big(x.out)+' answer</span>',br.left-rc.left+br.width/2,br.top-rc.top+20); };
  el.onmouseleave=function(){ el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); }); vTip(el.closest(".vcard"),null); };
}
window.addEventListener("resize",function(){ if(acShown()) drawUse(); });
/* one person, in the side panel */
function personDetails(n,keep){
  var p=acPerson(n); if(!p) return; var L=p.limits, lim=function(v,t){ return v?big(v)+" "+t:"No limit"; }, now=Date.now()/1000;
  var keys=p.keys.map(function(k){ var d=acDaysLeft(k);
    return '<div class="ackeyrow"><div class="h"><b>'+esc(k.label)+'</b><code>'+esc(k.hint)+'</code>'+(k.state?'<span class="muted">'+(k.state==="revoked"?"Revoked":"Expired")+'</span>':'<span class="g">'+acArm("rot|"+k.id,"Rotate",'title="Make a new key. The old one works for '+AC.defaults.grace_hours+' more hours."',"btn small")+acArm("rev|"+k.id,"Revoke",'title="The key stops working at once"',"btn small")+'</span>')+'</div>'+
      '<div class="d">'+[k.state?"":k.expires?(d<=1&&k.expires-now<86400?"Expires in "+Math.max(1,Math.round((k.expires-now)/3600))+" h":"Expires "+acDate(k.expires)):"Never expires","last used "+(k.used?ago(k.used):"never"),k.models.length?"only "+k.models.join(", "):"",k.networks.length?"from "+k.networks.join(", "):""].filter(Boolean).map(esc).join(" · ")+'</div></div>'; }).join("");
  var h=analysisCard("Keys",keys||'<span class="muted">No keys. Use New key to make one.</span>')+
    analysisCard("Limits",'<table>'+kv("Requests",lim(L.rpm,"a minute"))+kv("At the same time",L.concurrent?String(L.concurrent):"No limit")+kv("Tokens",lim(L.tpm,"a minute"))+kv("Tokens a day",L.tokens_per_day?big(L.tokens_per_day):"No limit")+kv("Models",esc(p.models.join(", ")||"All"))+'</table>')+
    analysisCard("Use",'<table><thead><tr><th style="text-align:left"></th><th class="num">Requests</th><th class="num">Question tokens</th><th class="num">Answer tokens</th></tr></thead><tbody>'+[["Today",p.today],["Last 30 days",p.month]].map(function(x){ return '<tr><td>'+x[0]+'</td><td class="num">'+big(x[1].requests||0)+'</td><td class="num">'+big(x[1].in||0)+'</td><td class="num">'+big(x[1].out||0)+'</td></tr>'; }).join("")+'</tbody></table>');
  var a='data-acn="'+esc(n)+'"';
  sideOpen({key:"person|"+n,sub:"API access"+(p.enabled?"":" · switched off"),title:n,html:h,keep:keep,actions:[xb("",a+' data-acdo="newkey"',"New key"),xb("x2",a+' data-acdo="edit"',"Edit limits"),
    p.enabled?acArm("off|"+n,"Switch off",'title="All keys of this person stop working until you switch them on again"',"xbtn x2"):xb("x2",a+' data-acdo="on"',"Switch on"),acArm("del|"+n,"Remove",'title="Remove this person and all their keys"',"xbtn danger")]});
}
function acField(id,label,input,sub){ return '<div class="srow"><label class="lbl" for="'+id+'">'+label+'</label>'+input+(sub?'<div class="sub">'+sub+'</div>':'')+'</div>'; }
function acLimitFields(L,models){
  var n=function(id,k){ return '<input id="'+id+'" type="number" min="0" step="1" value="'+(L[k]||"")+'" placeholder="No limit">'; };
  return '<div class="acnum">'+acField("ac-rpm","Requests a minute",n("ac-rpm","rpm"))+acField("ac-con","At the same time",n("ac-con","concurrent"))+
    acField("ac-tpm","Tokens a minute",n("ac-tpm","tpm"),"Question and answer together.")+acField("ac-tpd","Tokens a day",n("ac-tpd","tokens_per_day"),"Starts again at midnight.")+'</div>'+
    acField("ac-models","Models",'<input id="ac-models" type="text" value="'+esc(models.join(", "))+'" placeholder="All shared models" spellcheck="false" autocomplete="off">',"Shared names this person may use, with commas between them. Leave empty for all.");
}
function acList(id){ return $("#"+id).value.split(",").map(function(x){ return x.trim(); }).filter(Boolean); }
function acLimitData(){ return {rpm:$("#ac-rpm").value||0,concurrent:$("#ac-con").value||0,tpm:$("#ac-tpm").value||0,tokens_per_day:$("#ac-tpd").value||0,models:acList("ac-models")}; }
function personEdit(n){
  var p=acPerson(n); if(!p) return;
  sideOpen({key:"person|"+n,sub:"Edit limits",title:n,editing:true,html:'<div class="pedit">'+acLimitFields(p.limits,p.models)+'<div id="ac-msg" class="sub" style="color:var(--bad)" role="alert"></div></div>',actions:[xb("",'data-acdo="save" data-acn="'+esc(n)+'"',"Save"),xb("x2",'data-acdo="back" data-acn="'+esc(n)+'"',"Cancel")]});
  tipify($("#rpbody"));
}
/* the dialog: a new person, a new key, and the key itself, which is shown once */
function acDays(){ return '<select id="ac-days">'+[[30,"30 days"],[90,"90 days"],[180,"180 days"],[365,"1 year"],[0,"Never"]].map(function(x){ return '<option value="'+x[0]+'"'+(x[0]===AC.defaults.days?" selected":"")+'>'+x[1]+'</option>'; }).join("")+'</select>'; }
function acOpen(kind,name){
  ACD={kind:kind,name:name||""}; $("#actitle").textContent=kind==="add"?"Add person":"New key for "+name; $("#acgo").textContent=kind==="add"?"Add and create key":"Create key"; $("#acgo").hidden=false; $("#acgo").disabled=false; $("#acclose").textContent="Close";
  $("#acbody").innerHTML=(kind==="add"?acField("ac-name","Name",'<input id="ac-name" type="text" maxlength="64" placeholder="asha" spellcheck="false" autocomplete="off">',"A person or a program. Letters, digits and . _ @ -"):"")+
    '<div class="acnum">'+acField("ac-label","Key label",'<input id="ac-label" type="text" maxlength="64" value="'+(kind==="add"?"default":"")+'" placeholder="laptop" spellcheck="false" autocomplete="off">',"What the key is for. Give every laptop or program its own key, so one can be stopped without the others.")+acField("ac-days","Expires after",acDays(),"The key stops working then. Rotate it before that.")+'</div>'+
    (kind==="add"?'<div class="srow"><details><summary>Limits</summary><div style="margin-top:12px">'+acLimitFields(AC.defaults,[])+'</div></details></div>':
      acField("ac-kmodels","Only these models",'<input id="ac-kmodels" type="text" placeholder="All this person may use" spellcheck="false" autocomplete="off">',"Shared names, with commas between them.")+acField("ac-net","Only from",'<input id="ac-net" type="text" placeholder="Anywhere" spellcheck="false" autocomplete="off">',"Addresses or networks the key may be used from, such as 10.0.0.0/8."))+
    '<div id="ac-msg" class="sub" style="color:var(--bad);margin-top:12px" role="alert"></div>';
  tipify($("#acbody")); if(!$("#acbox").open) $("#acbox").showModal(); setTimeout(function(){ var e=$(kind==="add"?"#ac-name":"#ac-label"); if(e) e.focus(); },60);
}
function acShowKey(name,key){
  ACD=null; $("#actitle").textContent="API key for "+name; $("#acgo").hidden=true; $("#acclose").textContent="Done";
  $("#acbody").innerHTML='<p style="margin:0 0 12px">Copy the key now and send it privately. It is not shown again.</p><div class="ackey"><input id="ac-key" type="text" readonly aria-label="API key"><button type="button" class="btn primary" id="ac-keycopy">Copy</button></div><p class="muted" style="margin:16px 0 0;font-size:14px">If it is lost or leaked, revoke it and make a new one.</p>';
  $("#ac-key").value=key; if(!$("#acbox").open) $("#acbox").showModal(); $("#ac-key").select();
}
$("#acclose").addEventListener("click",function(){ $("#acbox").close(); });
$("#acbox").addEventListener("close",function(){ $("#acbody").innerHTML=""; ACD=null; });
$("#acbox").addEventListener("keydown",function(e){ if(e.key==="Enter"&&e.target.tagName==="INPUT"&&ACD&&!$("#acgo").disabled){ e.preventDefault(); $("#acgo").click(); } });
$("#acgo").addEventListener("click",function(){
  if(!ACD) return; var f={action:ACD.kind==="add"?"add":"key",name:ACD.kind==="add"?$("#ac-name").value.trim():ACD.name,label:$("#ac-label").value.trim(),days:$("#ac-days").value};
  if(!f.name){ $("#ac-msg").textContent="Give a name."; $("#ac-name").focus(); return; } if(!f.label){ $("#ac-msg").textContent="Give the key a label."; $("#ac-label").focus(); return; }
  if(ACD.kind==="add") Object.assign(f,acLimitData()); else { f.models=acList("ac-kmodels"); f.networks=acList("ac-net"); }
  $("#acgo").disabled=true; $("#ac-msg").textContent="";
  acApi(f).then(function(r){ if(!r.ok){ $("#acgo").disabled=false; $("#ac-msg").textContent=r.j.error||"That did not work."; return; } acShowKey(f.name,r.j.key); acLoad(); })
    .catch(function(){ $("#acgo").disabled=false; $("#ac-msg").textContent="The page could not reach the hub."; });
});
function acDo(form,said){ return acApi(form).then(function(r){ if(!r.ok) toast(r.j.error||"That did not work."); else if(r.j.key) acShowKey((RS&&RS.key.slice(7))||form.name||"",r.j.key); else if(said) toast(said,{check:true}); return acLoad().then(function(){ return r.ok; }); }).catch(function(){ toast("The page could not reach the hub."); }); }
document.addEventListener("input",function(e){ if(e.target.id==="apq"){ ACF.q=e.target.value; PG.ap=0; renderAccess(); } });
document.addEventListener("click",function(e){
  var t=e.target, b; if(!t.closest) return;
  if(t.closest("#ac-add")){ if(AC) acOpen("add"); return; }
  if(t.closest("#ac-share")){ launchForm.hours=""; openStart("serve"); launchForm.shareOn=true; if(launchForm.opts) renderStart(); return; }
  if((b=t.closest("[data-actab]"))){ ACF.tab=b.getAttribute("data-actab"); acConnect(); return; }
  if((b=t.closest("[data-accopy]"))){ copyText($("#acconn")._code,"Copied.",b); return; }
  if((b=t.closest("#ac-keycopy"))){ copyText($("#ac-key").value,"Key copied.",b); return; }
  if((b=t.closest("#ac-gwb"))){ if(ACBUSY||!AC) return; var on=!!AC.gateway;
    if(on&&!(ACARM.k==="gw"&&Date.now()<ACARM.until)){ ACARM={k:"gw",until:Date.now()+5000}; renderAccess(); setTimeout(renderAccess,5100); return; }
    ACBUSY=true; ACARM={k:"",until:0}; renderAccess(); acDo({action:on?"stop":"start"},on?"Gateway stopped.":"Gateway started. It answers only on this machine.").then(function(){ ACBUSY=false; renderAccess(); }); return; }
  if((b=t.closest("[data-acarm]"))){ var k=b.getAttribute("data-acarm"), p=k.split("|"), v=k.slice(p[0].length+1);
    if(!(ACARM.k===k&&Date.now()<ACARM.until)){ ACARM={k:k,until:Date.now()+5000}; renderAccess(); setTimeout(renderAccess,5100); return; }
    ACARM={k:"",until:0};
    if(p[0]==="rot") acDo({action:"rotate",key:v}); else if(p[0]==="rev") acDo({action:"revoke",key:v},"Key revoked."); else if(p[0]==="off") acDo({action:"off",name:v},v+" is switched off."); else if(p[0]==="del") acDo({action:"remove",name:v},v+" was removed.");
    return; }
  if((b=t.closest("[data-acdo]"))){ var n=b.getAttribute("data-acn"), what=b.getAttribute("data-acdo");
    if(what==="newkey") acOpen("key",n); else if(what==="edit") personEdit(n); else if(what==="back"){ RS.editing=false; personDetails(n); } else if(what==="on") acDo({action:"on",name:n},n+" is switched on.");
    else if(what==="save"){ b.disabled=true; acApi(Object.assign({action:"limits",name:n},acLimitData())).then(function(r){ b.disabled=false; if(!r.ok){ $("#ac-msg").textContent=r.j.error; return; } RS.editing=false; toast("Limits saved.",{check:true}); acLoad().then(function(){ personDetails(n); }); }).catch(function(){ b.disabled=false; $("#ac-msg").textContent="The page could not reach the hub."; }); }
    return; }
  if((b=t.closest("#asrows tr[data-acjob]"))&&!t.closest("[data-jcp]")){ go("home"); jselect(Number(b.getAttribute("data-acjob"))); }
});
if(acShown()) acLoad();
/* ---- Home charts, drawn as plain SVG from the runs the page already has ---- */
var MON=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function vDay(d){ return MON[d.getMonth()]+" "+d.getDate(); }
function vNice(m){ if(m<=4) return Math.max(1,Math.ceil(m)); var p=Math.pow(10,Math.floor(Math.log10(m))), f=m/p; return (f<=1?1:f<=2?2:f<=5?5:10)*p; }
function vTip(card,html,x,y){
  var t=card.querySelector(".vtip"); if(!html){ if(t) t.remove(); return; }
  if(!t){ t=document.createElement("div"); t.className="vtip"; card.appendChild(t); }
  t.innerHTML=html; var cw=card.clientWidth, tw=t.offsetWidth;
  t.style.left=Math.max(8,Math.min(cw-tw-8,x-tw/2))+"px"; t.style.top=Math.max(8,y-t.offsetHeight-12)+"px";
}
function vBarPath(x,y,w,h){ var r=Math.min(4,w/2,h); return "M"+x+","+(y+h)+"V"+(y+r)+"Q"+x+","+y+" "+(x+r)+","+y+"H"+(x+w-r)+"Q"+(x+w)+","+y+" "+(x+w)+","+(y+r)+"V"+(y+h)+"Z"; }
function vH(el){ var h=el.clientHeight-24; return h>=100?Math.min(h,520):180; }
function drawActivity(runs){
  var el=$("#v-act"); if(!el||!el.clientWidth) return;
  var today=new Date(); today.setHours(0,0,0,0);
  var days=[]; for(var i=29;i>=0;i--){ var d=new Date(today); d.setDate(d.getDate()-i); days.push({d:d,n:0,ok:0,bad:0,live:0}); }
  var t0=days[0].d.getTime();
  runs.forEach(function(r){ if(!r.started) return; var k=Math.floor((r.started*1000-t0)/86400000); if(k<0||k>29) return; var x=days[k]; x.n++;
    if(r.status==="FINISHED") x.ok++; else if(r.status==="FAILED"||r.status==="KILLED") x.bad++; else x.live++; });
  var total=days.reduce(function(a,x){return a+x.n},0);
  $("#v-act-n").innerHTML=total+'<small>'+(total===1?"run":"runs")+'</small>';
  if(!total){ el.innerHTML='<div class="empty">No runs started in the last 30 days.</div>'; return; }
  var W=el.clientWidth-48, H=vH(el), L=28, B=22, T=8, pw=W-L, ph=H-B-T, max=vNice(Math.max.apply(null,days.map(function(x){return x.n}))), band=pw/30, bw=Math.max(2,Math.min(16,band-2));
  var y=function(v){ return T+ph-ph*v/max; };
  var g=[0,max/2,max].filter(function(v,i,a){ return i===0||v!==a[i-1]; }).map(function(v){ return '<line class="grid" x1="'+L+'" x2="'+W+'" y1="'+y(v)+'" y2="'+y(v)+'"/><text class="axis" x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+(v%1?v.toFixed(1):v)+'</text>'; }).join("");
  var bars=days.map(function(x,i){ var cx=L+band*i+band/2, h=ph*x.n/max;
    return '<g data-i="'+i+'"><rect class="hit" x="'+(L+band*i)+'" y="'+T+'" width="'+band+'" height="'+ph+'"/>'+(x.n?'<path class="bar" d="'+vBarPath(cx-bw/2,y(x.n),bw,h)+'"/>':'')+'</g>'; }).join("");
  var xl=days.map(function(x,i){ return (i%7===2||i===29)?'<text class="axis" x="'+(L+band*i+band/2)+'" y="'+(H-4)+'" text-anchor="middle">'+(i===29?"Today":vDay(x.d))+'</text>':''; }).join("");
  el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'" height="'+H+'" role="img" aria-label="Runs started per day over the last 30 days, '+total+' in all">'+g+bars+xl+'</svg>'+
    '<table class="vh"><caption>Runs started per day</caption><tr><th>Day</th><th>Runs</th><th>Finished</th><th>Failed</th></tr>'+days.filter(function(x){return x.n}).map(function(x){ return '<tr><td>'+vDay(x.d)+'</td><td>'+x.n+'</td><td>'+x.ok+'</td><td>'+x.bad+'</td></tr>'; }).join("")+'</table>';
  el.onmousemove=function(e){ var gg=e.target.closest&&e.target.closest("g[data-i]"), card=el.closest(".vcard");
    el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); });
    if(!gg){ vTip(card,null); return; } gg.classList.add("on"); var x=days[+gg.getAttribute("data-i")], rc=card.getBoundingClientRect(), br=gg.getBoundingClientRect();
    vTip(card,'<b>'+vDay(x.d)+'</b><br>'+(x.n?x.n+(x.n===1?" run":" runs")+'<br><span>'+[x.ok?x.ok+" finished":"",x.bad?x.bad+" failed or stopped":"",x.live?x.live+" running":""].filter(Boolean).join(" · ")+'</span>':'<span>No runs</span>'),br.left-rc.left+br.width/2,br.top-rc.top+ (el.querySelector("svg").getBoundingClientRect().height*0.1)); };
  el.onmouseleave=function(){ el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); }); vTip(el.closest(".vcard"),null); };
}
document.addEventListener("change",function(e){ if(e.target&&e.target.id==="v-loss-m"){ try{ localStorage.setItem("exa-lossm",e.target.value); }catch(x){} drawHomeCharts(); } });
function drawLoss(runs){
  var el=$("#v-loss"); if(!el||!el.clientWidth) return;
  var done=runs.filter(function(r){ return r.status==="FINISHED"&&r.eval_loss!=null&&isFinite(+r.eval_loss)&&r.started; });
  /* eval loss only compares within one model: pick which one (default: the model of the latest finished run) */
  var ms=[]; done.slice().sort(function(a,b){ return b.started-a.started; }).forEach(function(r){ var m=r.model||"Other"; if(ms.indexOf(m)<0) ms.push(m); });
  var pick=""; try{ pick=localStorage.getItem("exa-lossm")||""; }catch(e){} if(ms.indexOf(pick)<0) pick=ms[0]||"";
  var sel=$("#v-loss-m"); if(sel){ sel.hidden=ms.length<2; var oh=ms.map(function(m){ return '<option>'+esc(m)+'</option>'; }).join(""); if(sel.getAttribute("data-h")!==oh){ sel.innerHTML=oh; sel.setAttribute("data-h",oh); } if(sel.value!==pick) sel.value=pick; }
  var pts=done.filter(function(r){ return ms.length<2||(r.model||"Other")===pick; }).map(function(r){ return {t:r.started,v:+r.eval_loss,r:r}; }).sort(function(a,b){ return a.t-b.t; }).slice(-60);
  var best=pts.length?Math.min.apply(null,pts.map(function(p){return p.v})):null;
  $("#v-loss-n").innerHTML=best!=null?formatNumber(best,3)+'<small>best</small>':"";
  if(pts.length<2){ el.innerHTML='<div class="empty">'+(pts.length?"One finished run so far. The trend shows after the second.":"Eval loss shows here once runs finish with a validation split.")+'</div>'; return; }
  var W=el.clientWidth-48, H=vH(el), L=48, R=72, B=22, T=12, pw=W-L-R, ph=H-B-T;
  var lo=Math.min.apply(null,pts.map(function(p){return p.v})), hi=Math.max.apply(null,pts.map(function(p){return p.v})), pad=(hi-lo)*0.12||lo*0.05||0.1; lo=Math.max(0,lo-pad); hi=hi+pad;
  var t0=pts[0].t, t1=pts[pts.length-1].t, span=Math.max(1,t1-t0);
  var x=function(t){ return L+pw*(t-t0)/span; }, y=function(v){ return T+ph-ph*(v-lo)/(hi-lo); };
  var dp=Math.min(4,Math.max(2,Math.ceil(-Math.log10((hi-lo)/2||1))));   /* enough decimals that the three labels differ */
  var ticks=[lo,(lo+hi)/2,hi].map(function(v){ return '<line class="grid" x1="'+L+'" x2="'+(L+pw)+'" y1="'+y(v)+'" y2="'+y(v)+'"/><text class="axis" x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+formatNumber(v,dp)+'</text>'; }).join("");
  var run=Infinity, step="";
  pts.forEach(function(p,i){ var nb=Math.min(run,p.v); step+=(i?"H"+x(p.t)+"V"+y(nb):"M"+x(p.t)+","+y(nb)); run=nb; });
  step+="H"+(L+pw);
  var dots=pts.map(function(p,i){ return '<g data-i="'+i+'"><circle class="hit" cx="'+x(p.t)+'" cy="'+y(p.v)+'" r="11"/><circle class="dot" cx="'+x(p.t)+'" cy="'+y(p.v)+'" r="4"/></g>'; }).join("");
  var d0=new Date(t0*1000), d1=new Date(t1*1000);
  el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'" height="'+H+'" role="img" aria-label="Eval loss of '+pts.length+' finished runs over time; best '+formatNumber(best,3)+'">'+ticks+
    '<path class="best" d="'+step+'"/><text class="lbl" x="'+(L+pw+8)+'" y="'+(y(run)+4)+'">best '+formatNumber(run,3)+'</text>'+dots+
    '<text class="axis" x="'+L+'" y="'+(H-4)+'">'+vDay(d0)+'</text><text class="axis" x="'+(L+pw)+'" y="'+(H-4)+'" text-anchor="end">'+vDay(d1)+'</text></svg>'+
    '<table class="vh"><caption>Eval loss of finished runs</caption><tr><th>Run</th><th>Started</th><th>Eval loss</th></tr>'+pts.map(function(p){ return '<tr><td>'+esc(p.r.name)+'</td><td>'+vDay(new Date(p.t*1000))+'</td><td>'+formatNumber(p.v,3)+'</td></tr>'; }).join("")+'</table>';
  el.onmousemove=function(e){ var gg=e.target.closest&&e.target.closest("g[data-i]"), card=el.closest(".vcard");
    el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); });
    if(!gg){ vTip(card,null); return; } gg.classList.add("on"); var p=pts[+gg.getAttribute("data-i")], rc=card.getBoundingClientRect(), br=gg.querySelector(".dot").getBoundingClientRect();
    vTip(card,'<b>'+esc(p.r.name)+'</b><br>eval loss '+formatNumber(p.v,3)+'<br><span>'+vDay(new Date(p.t*1000))+(p.r.dataset&&p.r.dataset.name?" · "+esc(p.r.dataset.name):"")+'</span>',br.left-rc.left+br.width/2,br.top-rc.top); };
  el.onmouseleave=function(){ el.querySelectorAll("g.on").forEach(function(o){ o.classList.remove("on"); }); vTip(el.closest(".vcard"),null); };
  el.onclick=function(e){ var gg=e.target.closest&&e.target.closest("g[data-i]"); if(gg){ var p=pts[+gg.getAttribute("data-i")]; go("train"); runDetails(p.r.run_id); } };
}
function drawHomeCharts(){ var runs=(state&&state.runs)||[]; try{ drawActivity(runs); drawLoss(runs); }catch(e){} }
window.addEventListener("resize",function(){ clearTimeout(drawHomeCharts.t); drawHomeCharts.t=setTimeout(drawHomeCharts,150); });
function modelOf(j){ return String((j.serve&&j.serve.model)||jobLabel(j)).split("/").filter(Boolean).pop(); }
/* once, when a shared model that was loading while this page was open can be used */
function sharedReady(){ var L=sharedReady.wait=sharedReady.wait||{};
  serveJobs().forEach(function(j){ if(!j.share) return; if(!(j.serve&&j.serve.ready)) L[j.id]=1; else if(L[j.id]){ delete L[j.id]; toast(j.share+" is ready. People with an API key can use it while the gateway runs."); } }); }
function renderChat(){
  if(!state) return;
  try{ renderDeploy(); }catch(e){}
  sharedReady();
  var sj=chatJobs(), shared=serveJobs().filter(function(j){return j.share}), ready=sj.filter(function(j){return j.serve&&j.serve.ready});
  var info=$("#chat-info"), live=$("#chat-live");
  if(!ready.length){
    chat.open=false; live.hidden=true; info.hidden=false; chat.loading=chat.loading||{}; sj.forEach(function(j){ chat.loading[j.id]=true; });
    setHtml(info,'<div class="dth"><h2>Chat</h2><span>Ask one or more models a question</span></div><div class="xempty">'+(sj.length?'<b>Loading '+esc(sj.map(jobLabel).join(", "))+'</b>Job #'+esc(sj.map(function(j){return j.id}).join(", #"))+'. Loading takes a few minutes. Then an Open chat button appears here.':
      shared.length?'<b>'+esc(shared.map(function(j){return j.share}).filter(function(n,i,a){return a.indexOf(n)===i}).join(", "))+' is shared with API keys</b>People and programs use it through the gateway. To chat here, start a model with Chat on this dashboard.<div class="actions" style="justify-content:flex-start;margin-top:12px">'+shareLink("btn small")+'</div>':
      '<b>No endpoint is running</b>Use Start inference to load a model.')+'</div>');
    renderDeploy(); return;
  }
  var cur=ready.filter(function(j){return j.id===chat.job})[0]||ready[0];
  chat.job=cur.id;
  if(chat.loading) ready.forEach(function(j){ if(!chat.loading[j.id]) return; delete chat.loading[j.id]; if(XCUR!=="inference"||chat.open) toast(modelOf(j)+" is ready. Choose Open chat on the Inference page to use it."); });
  info.hidden=chat.open; live.hidden=!chat.open;
  if(!chat.open){                                 /* the chat opens when it is asked for, never by itself */
    setHtml(info,'<div class="dth"><h2>Chat</h2><span>Ask one or more models a question</span></div><div class="xempty"><b>'+esc(ready.map(modelOf).join(", "))+(ready.length>1?" are":" is")+' ready</b>Job #'+esc(ready.map(function(j){return j.id}).join(", #"))+'<div class="actions" style="justify-content:flex-start;margin-top:12px"><button type="button" class="btn small primary" data-chat="'+esc(cur.id)+'">Open chat</button></div></div>');
    return;
  }
  loadCompareOpts();
  $("#chat-model").textContent=cur.serve.model||cur.name;
  $("#chat-adapter").textContent=cur.serve.adapter?"with "+cur.serve.adapter:"without an adapter";
  setHtml($("#chat-stats"),chatStats(cur));
  chat.media=(cur.serve.modalities||[]).filter(function(m){return m!=="text"});
  $("#chat-attachbtn").hidden=!chat.media.length;
  $("#chat-file").accept=chat.media.map(function(m){return m+"/*"}).join(",");
  if(!chat.media.length&&chat.pending.length){ chat.pending=[]; renderAttached(); }
  var others=ready.filter(function(j){return j.id!==cur.id}), okIds={};
  others.forEach(function(j){ okIds[j.id]=1; }); Object.keys(chat.with).forEach(function(id){ if(!okIds[id]) delete chat.with[id]; });
  others.forEach(function(j){ if(chat.autoWith[j.id]&&chat.with[j.id]===undefined) chat.with[j.id]=true; });   /* one started from here joins the comparison */
  var wl=sj.map(function(j){ var on=j.id===cur.id, up=j.serve&&j.serve.ready;
    var name=up?String(j.serve.model||j.name).split("/").filter(Boolean).pop():jobLabel(j);
    var sub=up?[j.serve.adapter,"#"+j.id].filter(Boolean).join(" · "):"Loading · #"+j.id;
    return '<div class="epi'+(on?" on":"")+'"><button type="button" data-ep="'+esc(j.id)+'"'+(on?' aria-current="true"':'')+(up?"":" disabled")+' title="'+esc(name+" · "+sub)+'"><b>'+esc(name)+'</b><span>'+esc(sub)+'</span></button>'+
      (up&&!on?'<label title="Send each question to this one too"><input type="checkbox" data-with="'+esc(j.id)+'"'+(chat.with[j.id]?" checked":"")+'>Compare</label>':'')+'</div>'; }).join("")+compareStarter();
  if(wl!==chat.withHtml&&document.activeElement!==$("#chat-cmpsel")){ chat.withHtml=wl; $("#chat-withlist").innerHTML=wl; }   /* a list being picked from stays open */
  var hasAdapter=!!cur.serve.adapter;
  $("#chat-mode").hidden=!hasAdapter;            /* a base model alone has nothing to switch between */
  if(!hasAdapter) setMode("tuned");
}
function chatStats(j){                            /* one line of live numbers from the server */
  var m=(j.serve&&j.serve.metrics)||{}, left=j.limit_s&&j.elapsed_s!=null?Math.max(0,j.limit_s-j.elapsed_s):null, out=[];
  var sec=function(v){ return (v<10?v.toFixed(1):Math.round(v))+" s"; }, add=function(k,v){ out.push('<div><dt>'+k+'</dt><dd>'+esc(v)+'</dd></div>'); };
  if(j.serve&&j.serve.engine) add("Engine",ENGINES[j.serve.engine]||j.serve.engine);
  if(m.requests!=null) add("Requests",m.requests);
  if(m.avg_first_token_s!=null) add("First token",sec(m.avg_first_token_s));
  if(m.tokens_per_s!=null) add("Speed",m.tokens_per_s+" tokens/s");
  if(m.errors) add("Errors",m.errors);
  if(left!=null){ var h=Math.floor(left/3600), mi=Math.floor(left%3600/60); add("Time left",(h?h+" h ":"")+mi+" min"); }
  return out.join("");
}
var compareOpts=null;                             /* what can be started to compare: the shared base models and your trained runs */
function compareStarter(){
  if(!compareOpts) return '<div class="pstart"><div class="sub">Loading the models you can start …</div></div>';
  var cat=compareOpts.model_catalog||[], rs=compareOpts.runs||[];
  if(!cat.length&&!rs.length) return "";
  var opt=function(v,l){ return '<option value="'+esc(v)+'"'+(chat.cmpPick===v?" selected":"")+'>'+esc(l)+'</option>'; };
  var starting=Object.keys(chat.autoWith).filter(function(id){ return !(state.jobs||[]).some(function(j){return j.id===id&&j.serve&&j.serve.ready}); });
  return '<div class="pstart"><div class="sub">Start another model</div><select id="chat-cmpsel" aria-label="Model to start">'+
    (rs.length?'<optgroup label="Your trained runs">'+rs.map(function(r){return opt("run:"+r.run_id,r.name||r.run_id)}).join("")+'</optgroup>':"")+
    (cat.length?'<optgroup label="Shared base models">'+cat.map(function(m){return opt("model:"+m.path,(m.path||"").split("/").filter(Boolean).pop())}).join("")+'</optgroup>':"")+
    '</select><button class="btn small" id="chat-cmpgo" type="button">Start</button>'+
    (starting.length?'<div class="sub">Starting: job #'+starting.map(esc).join(", #")+'. It joins the comparison when its model is loaded.</div>':'')+'</div>';
}
function loadCompareOpts(){
  if(compareOpts) return;
  api("api/launch",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){ compareOpts=r.j||{}; chat.withHtml=null; renderChat(); }).catch(function(){});
}
function startCompare(){
  var v=$("#chat-cmpsel")&&$("#chat-cmpsel").value; if(!v) return;
  var f={action:"start",kind:"serve",hours:"2"}; if(v.indexOf("model:")===0) f.model=v.slice(6); else f.run=v.slice(4);
  var btn=$("#chat-cmpgo"); btn.disabled=true; btn.textContent="Starting …";
  var done=function(job,err){ btn.disabled=false; btn.textContent="Start";
    if(job){ chat.autoWith[job]=true; chat.withHtml=null; toast("Endpoint submitted as job #"+job+". It joins the comparison when its model is loaded.",{ms:9000}); refresh(); }
    else toast("Not started: "+(err||"see the Jobs list"),{ms:9000}); };
  postLaunch(f).then(function(r){
    var j=r.j||{}; if(j.error) return done(null,j.error); if(j.job) return done(j.job);
    if(!j.pending) return done(null,j.output);
    var tries=0, look=function(){ api("api/launch?pending="+encodeURIComponent(j.pending),{headers:{"X-Requested-With":"bhaskera"}}).then(function(p){
      var q=p.j||{}; if(!q.done){ if(++tries<200) setTimeout(look,1500); else done(null,"no answer yet; look under Jobs"); return; }
      done(q.ok&&q.job?q.job:null,(q.output||"").split("\n").filter(Boolean).pop()); }); };
    look();
  }).catch(function(){ done(null,"the page could not reach the hub"); });
}
function setMode(m){
  chat.mode=m;
  Array.prototype.forEach.call($("#chat-mode").querySelectorAll("button"), function(b){ b.setAttribute("aria-pressed", b.getAttribute("data-m")===m?"true":"false"); });
}
function addUser(text,files){
  var d=document.createElement("div"); d.className="msg user";
  if(files&&files.length){
    var f=document.createElement("div"); f.className="files";
    files.forEach(function(a){ if(a.kind==="image"){ var im=document.createElement("img"); im.src=a.data; im.alt=a.name; f.appendChild(im); } else { var s=document.createElement("span"); s.textContent=a.kind+": "+a.name; f.appendChild(s); } });
    d.appendChild(f);
  }
  var t=document.createElement("div"); t.textContent=text; d.appendChild(t); $("#chat-msgs").appendChild(d); return d;
}
function addBot(){ var d=document.createElement("div"); d.className="msg bot"; $("#chat-msgs").appendChild(d); return d; }
function addPair(){
  var p=document.createElement("div"); p.className="pair";
  p.innerHTML='<div class="col tuned"><small>Tuned model</small><div class="txt"></div></div><div class="col base"><small>Base model</small><div class="txt"></div></div>';
  $("#chat-msgs").appendChild(p); return [p.querySelector(".tuned .txt"), p.querySelector(".base .txt")];
}
function scrollChat(){ var m=$("#chat-msgs"); m.scrollTop=m.scrollHeight; }
function streamAnswer(history,useAdapter,el,job){
  var ctrl=new AbortController(); chat.ctrls.push(ctrl); var text="";
  return fetch("api/chat?job="+encodeURIComponent(job||chat.job),{method:"POST",signal:ctrl.signal,
      headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},
      body:JSON.stringify({messages:history,stream:true,use_adapter:useAdapter,max_tokens:parseInt($("#chat-max").value,10),temperature:parseFloat($("#chat-temp").value)})})
    .then(function(res){
      if(!res.ok) return res.text().then(function(t){ var m=t; try{m=JSON.parse(t).error||t}catch(e){} throw new Error(m); });
      var reader=res.body.getReader(), dec=new TextDecoder(), buf="";
      function pump(){
        return reader.read().then(function(r){
          if(r.done) return text;
          buf+=dec.decode(r.value,{stream:true});
          var lines=buf.split("\n"); buf=lines.pop();
          for(var i=0;i<lines.length;i++){
            if(lines[i].indexOf("data: ")!==0) continue;
            var d=lines[i].slice(6); if(d==="[DONE]") return text;
            var j=JSON.parse(d); if(j.error) throw new Error(j.error);
            var c=j.choices&&j.choices[0]&&j.choices[0].delta&&j.choices[0].delta.content;
            if(c){ text+=c; el.textContent=text; scrollChat(); }
          }
          return pump();
        });
      }
      return pump();
    })
    .catch(function(e){ if(e.name!=="AbortError") el.textContent=(text?text+"\n":"")+"[could not get an answer: "+e.message+"]"; return text; });
}
function ask(text){
  chat.busy=true; $("#chat-send").hidden=true; $("#chat-stop").hidden=false;
  var files=chat.pending; chat.pending=[]; renderAttached();
  var content = files.length ? [{type:"text",text:text}].concat(files.map(function(a){ return {type:a.kind,data:a.data}; })) : text;
  var history=chat.messages.concat([{role:"user",content:content}]); addUser(text,files);
  var done, withIds=Object.keys(chat.with).filter(function(id){return chat.with[id]}).slice(0,3);
  if(withIds.length){
    var byId={}; serveJobs().forEach(function(j){ byId[j.id]=j; });
    var cols=(chat.mode==="both"?[{job:chat.job,adapter:true},{job:chat.job,adapter:false}]:[{job:chat.job,adapter:chat.mode!=="base"}]).concat(withIds.filter(function(id){return byId[id]}).map(function(id){ return {job:id,adapter:!!byId[id].serve.adapter}; })).slice(0,4);
    var p=document.createElement("div"); p.className="pair n"+cols.length;
    p.innerHTML=cols.map(function(c,i){ var j=byId[c.job]; var lab=j?serverLabel(j):"#"+c.job; if(j&&j.serve.adapter&&!c.adapter) lab=(j.serve.model||j.name)+" (base) · #"+j.id;
      return '<div class="col'+(i===0?" tuned":"")+'"><small>'+esc(lab)+'</small><div class="txt"></div></div>'; }).join("");
    $("#chat-msgs").appendChild(p);
    var tx=p.querySelectorAll(".txt");
    done=Promise.all(cols.map(function(c,i){ return streamAnswer(history,c.adapter,tx[i],c.job); })).then(function(a){ return a[0]; });
  } else if(chat.mode==="both"){
    var els=addPair();
    done=streamAnswer(history,true,els[0]).then(function(a){ return streamAnswer(history,false,els[1]).then(function(){ return a; }); });
  } else {
    var el=addBot();
    done=streamAnswer(history,chat.mode!=="base",el);
  }
  scrollChat();
  return done.then(function(answer){ if(answer) chat.messages=history.concat([{role:"assistant",content:answer}]); else chat.messages=history.slice(0,-1);
    }).then(function(){ chat.busy=false; chat.ctrls=[]; $("#chat-send").hidden=false; $("#chat-stop").hidden=true; $("#chat-input").focus(); });
}
$("#chat-form").addEventListener("submit", function(e){
  e.preventDefault(); var box=$("#chat-input"), text=box.value.trim();
  if((!text&&!chat.pending.length)||chat.busy||!chat.job) return;
  if(!text) text="Describe this."; box.value=""; ask(text);
});
$("#chat-input").addEventListener("keydown", function(e){ if(e.key==="Enter"&&!e.shiftKey){ e.preventDefault(); $("#chat-form").requestSubmit(); } });
$("#chat-stop").addEventListener("click", stopAll);
$("#chat-withlist").addEventListener("change", function(e){ if(e.target.id==="chat-cmpsel") chat.cmpPick=e.target.value; });
$("#chat-withlist").addEventListener("click", function(e){ if(e.target.id==="chat-cmpgo") startCompare(); });
$("#chat-withlist").addEventListener("change", function(e){ var b=e.target.closest("[data-with]"); if(!b) return;
  var n=Object.keys(chat.with).filter(function(id){return chat.with[id]}).length;
  if(b.checked&&n>=3){ b.checked=false; toast("Compare with at most three other servers."); return; }
  chat.with[b.getAttribute("data-with")]=b.checked; });
$("#chat-clear").addEventListener("click", function(){ stopAll(); chat.messages=[]; chat.pending=[]; renderAttached(); $("#chat-msgs").innerHTML=""; });
$("#chat-attachbtn").addEventListener("click", function(){ $("#chat-file").click(); });
$("#chat-file").addEventListener("change", function(e){ attachFiles(e.target.files); e.target.value=""; });
$("#chat-files").addEventListener("click", function(e){ var b=e.target.closest("[data-rm]"); if(b){ chat.pending.splice(parseInt(b.getAttribute("data-rm"),10),1); renderAttached(); } });
$("#chat-mode").addEventListener("click", function(e){ var b=e.target.closest("button"); if(b&&!b.disabled) setMode(b.getAttribute("data-m")); });
$("#chat-withlist").addEventListener("click", function(e){ var b=e.target.closest("[data-ep]"), id=b&&b.getAttribute("data-ep"); if(!b||b.disabled||id===String(chat.job)) return;
  stopAll(); chat.job=id; delete chat.with[id]; chat.messages=[]; $("#chat-msgs").innerHTML=""; renderChat(); });
$("#chat-temp").addEventListener("input", function(){ $("#chat-tempv").textContent=Number(this.value).toFixed(1); });
function evExtra(o){
  var X=launchForm.evx||{};
  return '<label>Questions per batch'+ti("How many questions go through the model at once. Auto finds the largest that fits in memory.")+' <input id="f-evbs" type="number" min="1" max="1024" value="'+esc(X.bs||"")+'" placeholder="auto" style="width:110px"></label>';
}
function evRes(o){
  var X=launchForm.evx||{}, gpn=parseInt(o.gpus_per_node,10)||1, g=[], i;
  for(i=1;i<=gpn;i++) g.push('<option value="'+i+'"'+(String(X.gp||"1")===String(i)?" selected":"")+'>'+i+'</option>');
  var dt=["bfloat16","float16","float32"].map(function(d){return '<option'+((X.dt||"bfloat16")===d?" selected":"")+'>'+d+'</option>'}).join("");
  return '<div class="srow"><label class="lbl">Resources</label><div class="chips evres">'+'<label>Nodes'+ti("More than one node is for a model too big for one node: vLLM splits it over all the nodes and the same tests ask it. Needs vLLM; 4-bit is then not used.")+' <input id="f-evnd" type="number" min="1" max="'+(o.max_nodes||64)+'" value="'+esc(X.nd||"1")+'" style="width:80px"'+(o.vllm?'':' disabled title="Needs vLLM"')+'></label>'+'<label>GPUs'+ti("Spread the model over several GPUs of the node, for a model too big for one GPU. The job is always one node.")+' <select id="f-evgp" style="width:80px">'+g.join("")+'</select></label>'+'<label>Precision'+ti("Number format the model is loaded in. bfloat16 is what training used.")+' <select id="f-evdt" style="width:130px">'+dt+'</select></label>'+'</div></div>';
}
function evTd(o){
  var X=launchForm.evx||{};
  return '<div class="evres" style="margin-top:8px">'+'<label>Tests folder'+ti("A folder of your own test definitions. Empty uses the usual tasks folder of your run folder.")+' <input id="f-evtd" data-path="data" type="text" value="'+esc(X.td||"")+'" placeholder="tasks folder of your run folder" style="width:340px"></label>'+'</div>';
}
function startClick(e){ var s=e.target.closest("[data-start]"); if(!s) return; launchForm.own.open=false; if(s.getAttribute("data-tool")) launchForm.tl.tool=s.getAttribute("data-tool"); openStart(s.getAttribute("data-start"), s.getAttribute("data-run")); }
["#runs","#jobs","#models","#datasec","#evrows","#chat-info","#pop","#rpanel"].forEach(function(id){ $(id).addEventListener("click", startClick); });      // the buttons of the Runs table, the empty Jobs box and the Models list

/* ---- cancel a job, close a chat server ---- */
function doCancel(id,label,btn){
  var now=Date.now();
  var held=btn&&btn.getAttribute("data-sure")==="1"; if(btn) btn.removeAttribute("data-sure");
  if(!held&&!(armed.id===String(id)&&now<armed.until)){      // without a hold, the first click only arms the button
    armed={id:String(id),until:now+5000}; if(btn){ btn.classList.add("confirm"); btn.textContent=confirmText(label); }
    setTimeout(function(){ if(armed.id===String(id)&&Date.now()>=armed.until){ armed={id:null,until:0}; refresh(); } },5200); return;
  }
  armed={id:null,until:0}; if(btn){ btn.disabled=true; btn.innerHTML='<span class="bspin" aria-hidden="true"></span>'+(/endpoint/i.test(label)?"Stopping…":"Cancelling…"); }
  api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify({action:"start",kind:"cancel",job:String(id)})}).then(function(r){
    if(r.j.error){ toast(r.j.error); if(btn){ btn.disabled=false; btn.textContent=label; } return; }
    if(r.j.ok) STOPPING[String(id)]=Date.now(); else if(btn){ btn.disabled=false; btn.textContent=label; }
    toast(r.j.ok?("Job #"+id+" is stopping. The cluster can take a minute to end it."):("Could not cancel job #"+id+": "+r.j.output)); refresh();
  }).catch(function(){ toast("The page could not reach the hub."); if(btn){ btn.disabled=false; btn.textContent=label; } });
}
document.addEventListener("click", function(e){ var b=e.target.closest("[data-cancel]"); if(b) doCancel(b.getAttribute("data-cancel"),b.getAttribute("data-label")||"Cancel job",b); });
$("#chat-hide").addEventListener("click", function(){ chat.open=false; renderChat(); });
$("#chat-close").addEventListener("click", function(){ if(chat.job) doCancel(chat.job,"Stop endpoint",$("#chat-close")); });

/* ---- start a job ---- */
var launchForm = {opts:null, kind:"train", run:"", note:"", evalSel:[], own:{name:"",data:"",q:"question",a:"answer",kind:"qa"}, shots:"", skipBase:false, rinfo:null, step:0, regname:"", alias:"",
  rc:{name:"",save:"",ep:"",cp:"",kind:"",mods:[],model:"",method:"",train:"",val:"",steps:"300",lr:"1e-4",rank:"16",batch:"",accum:"",every:"",ckpt:"on",keep:"",ckdir:"",tuning:"lora",evals:"",hsdp:"",stages:"",micro:"",yaml:"",copy:false,base:"",settings:{},open:{},raw:{train:"",val:"",format:"",seq:"",media:""},modelOther:false,dataMode:"",trainOther:false,valOther:false,trainPath:"",valPath:""}, nodes:2, hours:"", tasks:{}, quick:true, confirm:false, busy:false,
  sw:{name:"",mode:"grid",trials:"6",rows:[{k:"",v:""}]},
  tl:{tool:"recommend",mode:"",format:"",pii:true}, autoRestart:true};
var COMMON_TASKS=["arc_easy","hellaswag","winogrande","mmlu","gsm8k","truthfulqa_mc2"];
function api(path,opts){ return fetch(path,opts).then(function(r){ return r.json().then(function(j){ return {ok:r.ok,j:j}; }); }); }
function gpuType(){ var o=launchForm.opts||{}, ts=o.gpu_types||[], k=launchForm.gpu||o.default_gpu||""; return ts.filter(function(t){return t.name===k})[0]||null; }
function gpuParts(){ var t=gpuType(); return t&&t.partitions&&t.partitions.length?t.partitions:((launchForm.opts||{}).partitions||[]); }
function planFor(n){
  var rules=gpuParts().slice().sort(function(a,b){return a.max_nodes-b.max_nodes});
  for(var i=0;i<rules.length;i++){ if(n<=rules[i].max_nodes) return rules[i]; }
  return null;
}
function slotsFor(part){
  var p=(state&&state.partitions||[]).filter(function(x){return x.partition===part})[0];
  if(!p||p.max_submitted==null) return null;
  return {free:Math.max(0,p.max_submitted-p.submitted), max:p.max_submitted, run:p.max_running!=null?Math.max(0,p.max_running-p.running):null, runMax:p.max_running};
}
/* "1 of 2 can run now · 3 of 4 job slots free". A full running limit only queues the job; a full submit limit refuses it. */
function slotBits(sl,ne,bits){
  var q=false; if(sl.run!=null){ bits.push(sl.run+" of "+sl.runMax+" can run now"); if(sl.run<ne) q=true; }
  bits.push(sl.free+" of "+sl.max+" job slots free"); return {refuse:sl.free<ne, queue:q};
}
function slotSay(r){ return !r?"":r.refuse?"  ·  no free slot: the job is refused until one of yours ends":r.queue?"  ·  your other jobs use every running slot here: this one waits in the queue until one ends, or pick another partition":""; }
function val(id){ var e=$("#"+id); return e?e.value.trim():""; }
function testChips(o){
  var own=(o.own_tests||[]).filter(function(t){return COMMON_TASKS.indexOf(t)<0}), FEW=6, show=own, rest=0;
  if(!launchForm.allTests&&own.length>FEW){
    var on=own.filter(function(t){return launchForm.tasks[t]}), off=own.filter(function(t){return !launchForm.tasks[t]});
    show=on.concat(off.slice(0,Math.max(0,FEW-on.length))); rest=own.length-show.length;
  }
  var h=COMMON_TASKS.concat(show).map(function(t){return chip(t,!!launchForm.tasks[t],'data-t="'+esc(t)+'"')}).join("");
  if(rest>0) h+='<button type="button" class="chipb" data-alltests="1">+'+rest+' more</button>';
  else if(launchForm.allTests&&own.length>FEW) h+='<button type="button" class="chipb" data-alltests="0">Show fewer</button>';
  return h;
}
function chip(label,on,attr){ return '<button type="button" class="chipb" '+attr+' aria-pressed="'+(on?"true":"false")+'">'+esc(label)+'</button>'; }
function recipeName(f){ return f.replace(/\.ya?ml$/,""); }
function runInfo(id){ return (state&&state.runs||[]).filter(function(r){return r.run_id===id})[0]||{}; }
function checkpointRow(){
  var r=(launchForm.opts.runs||[]).filter(function(x){return x.run_id===launchForm.run})[0], steps=(r&&r.steps)||[];
  if(launchForm.ckptFor!==launchForm.run){ launchForm.ckpt=""; launchForm.ckptFor=launchForm.run; }
  if(!steps.length) return '<div class="srow"><label class="lbl">Checkpoint</label><div class="sub">The final model. This run kept no step checkpoints to choose from.</div></div>';
  return '<div class="srow"><label class="lbl">Checkpoint</label><select id="f-ckpt" class="runsel" aria-label="Which checkpoint to serve"><option value="">Final model (end of training)</option>'+
    steps.slice().reverse().map(function(n){ return '<option value="'+n+'"'+(String(launchForm.ckpt)===String(n)?" selected":"")+'>Step '+n.toLocaleString()+'</option>'; }).join("")+'</select>'+
    '<div class="sub">Leave it on the final model unless you want an earlier stage of the training: for example a step before the evaluation loss started rising, or to chat with two steps of one run side by side. An earlier step is turned into an adapter on the node first (a minute or so).</div></div>';
}
function runList(){
  var ok={}; (launchForm.opts.runs||[]).forEach(function(r){ ok[r.run_id]=1; });
  var rs=(state&&state.runs||[]).filter(function(r){return ok[r.run_id]}), multi=launchForm.kind==="eval";
  if(!rs.length) return '<div class="sub">No finished run has a saved adapter yet.</div>';
  if(launchForm.run&&!ok[launchForm.run]) launchForm.run="";
  launchForm.evalSel=launchForm.evalSel.filter(function(id){return ok[id]});
  var on=function(id){ return multi?launchForm.evalSel.indexOf(id)>=0:id===launchForm.run; };
  var label=function(r){ return r.name+" · "+ago(r.started)+(r.eval_loss!=null?" · eval loss "+formatNumber(r.eval_loss,3):"")+(r.lm_eval&&Object.keys(r.lm_eval).length?" · benchmarked":""); };
  var refs=[]; (launchForm.opts.models||[]).forEach(function(m){ (m.refs||[]).forEach(function(x){ if(ok[x.run_id]) refs.push({ref:x.ref,run:x.run_id,aliases:x.aliases||[],name:m.name}); }); });
  var regOpts=(launchForm.kind!=="register"&&refs.length)?'<optgroup label="Registered models">'+refs.map(function(x){
    return '<option value="'+esc(x.run)+'" data-reg="1">'+esc(x.ref+(x.aliases.length?" @"+x.aliases.join(" @"):""))+'</option>'; }).join("")+'</optgroup>':"";
  var h;
  if(!multi){
    h='<select id="f-runsel" class="runsel" aria-label="Trained model">'+(launchForm.run?'':'<option value="" selected disabled>Choose a trained model …</option>')+rs.map(function(r){
      return '<option value="'+esc(r.run_id)+'"'+(r.run_id===launchForm.run?" selected":"")+'>'+esc(label(r))+'</option>'; }).join("")+regOpts+'</select>';
  } else {
    var name=function(id){ var r=rs.filter(function(x){return x.run_id===id})[0]; return r?r.name:id; };
    h='<div class="chips">'+launchForm.evalSel.map(function(id){ return chip(name(id)+(launchForm.evalSel.length>1?" ×":""),true,'data-run="'+esc(id)+'"'); }).join("")+'</div>'+
      '<select id="f-runadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>'+
      rs.filter(function(r){return launchForm.evalSel.indexOf(r.run_id)<0}).map(function(r){ return '<option value="'+esc(r.run_id)+'">'+esc(label(r))+'</option>'; }).join("")+regOpts+'</select>';
  }
  if(multi) h+='<div class="sub" style="margin-top:8px">'+(launchForm.evalSel.length>1?launchForm.evalSel.length+" models chosen: one benchmark job each, then put them side by side under Compare models.":"Choose more than one to compare models: each gets its own job.")+'</div>';
  return h+'<input type="hidden" id="f-run" value="'+esc(launchForm.run)+'">';
}
/* One list of every model the job can use: runs you trained (with a saved adapter), registered versions, the base models shared on the
   cluster or downloaded, and any model folder of your own. A run is its run id; any other model is "m:" and its folder. */
function pickName(id){ if(id.indexOf("m:")===0){ var path=id.slice(2), m=((launchForm.opts&&launchForm.opts.model_catalog)||[]).filter(function(x){return x.path===path})[0]; return m?m.name:path.split("/").filter(Boolean).pop()||path; }
  var r=runInfo(id); return r.name||id.slice(0,8); }
function pickOptions(k,cat,skip){
  var ok={}; (launchForm.opts.runs||[]).forEach(function(r){ ok[r.run_id]=1; });
  var rs=(state&&state.runs||[]).filter(function(r){return ok[r.run_id]&&skip.indexOf(r.run_id)<0});
  var refs=[]; (launchForm.opts.models||[]).forEach(function(m){ (m.refs||[]).forEach(function(x){ if(ok[x.run_id]) refs.push({ref:x.ref,run:x.run_id,aliases:x.aliases||[]}); }); });
  var g=function(label,items){ return items.length?'<optgroup label="'+esc(label)+'">'+items.join("")+'</optgroup>':""; };
  return {ok:ok, first:(rs[0]&&rs[0].run_id)||(cat[0]&&"m:"+cat[0].path)||"",
    html:g("Trained by you",rs.map(function(r){ return '<option value="'+esc(r.run_id)+'">'+esc(r.name+" · "+ago(r.started)+(r.eval_loss!=null?" · eval loss "+formatNumber(r.eval_loss,3):""))+'</option>'; }))+
      g("Registered models",refs.filter(function(x){return skip.indexOf(x.run)<0}).map(function(x){ return '<option value="'+esc(x.run)+'">'+esc(x.ref+(x.aliases.length?" @"+x.aliases.join(" @"):""))+'</option>'; }))+
      g("Base models",cat.filter(function(m){return skip.indexOf("m:"+m.path)<0}).map(function(m){ return '<option value="m:'+esc(m.path)+'">'+esc(m.name+" · "+(m.kind||"text")+(m.size_gb?" · "+m.size_gb+" GB":""))+'</option>'; }))+
      '<optgroup label="Other"><option value="custom">A model folder of my own …</option></optgroup>'};
}
function customRow(){
  return '<div class="chips" style="margin-top:6px"><input id="f-mpath" type="text" data-path="dir" value="'+esc(launchForm.mpath||"")+'" placeholder="/path/to/model (a Hugging Face folder with config.json)" style="flex:1;min-width:320px">'+
    (launchForm.kind==="eval"?'<button type="button" class="btn small" id="f-maddgo">Add</button>':'')+'</div>';
}
function modelPicker(k,cat){
  var mo, h;
  if(k==="eval"){
    mo=pickOptions(k,cat,launchForm.evalSel);
    launchForm.evalSel=launchForm.evalSel.filter(function(id){ return id.indexOf("m:")===0||mo.ok[id]; });
    h='<div class="chips">'+launchForm.evalSel.map(function(id){ return chip(pickName(id)+(launchForm.evalSel.length>1?" ×":""),true,'data-run="'+esc(id)+'"'); }).join("")+'</div>'+
      '<select id="f-runadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>'+mo.html+'</select>'+(launchForm.addCustom?customRow():"")+
      '<div class="sub" style="margin-top:8px">'+(launchForm.evalSel.length>1?launchForm.evalSel.length+" models chosen: one benchmark job each, side by side under Compare models when they finish.":"Add more models to compare them: each gets its own job.")+'</div>';
    var one=launchForm.evalSel[0]||"";
    if(one&&one.indexOf("m:")<0) launchForm.run=one;
    return {html:h+'<input type="hidden" id="f-run" value="'+esc(launchForm.run)+'">', base:launchForm.evalSel.length===1&&one.indexOf("m:")===0};
  }
  mo=pickOptions(k,cat,[]);
  var pick=launchForm.pick;
  if(!pick||(pick!=="custom"&&pick.indexOf("m:")<0&&!mo.ok[pick])) pick=launchForm.pick=(launchForm.run&&mo.ok[launchForm.run])?launchForm.run:"";
  if(pick&&pick!=="custom"&&pick.indexOf("m:")<0) launchForm.run=pick;
  var custom=pick==="custom"||(pick.indexOf("m:")===0&&!cat.some(function(m){return "m:"+m.path===pick}));
  if(custom&&pick!=="custom"){ launchForm.mpath=pick.slice(2); }
  h='<select id="f-pick" class="runsel" aria-label="Model">'+(pick?'':'<option value="" selected disabled>Choose a model …</option>')+mo.html.replace('value="'+esc(custom?"custom":pick)+'"','value="'+esc(custom?"custom":pick)+'" selected')+'</select>'+(custom?customRow():"")+
    '<div class="sub">A run you trained serves with its adapter; a base model or your own folder is used as it is.</div>';
  var more=launchForm.serveMore=(launchForm.serveMore||[]).filter(function(id){ return id!==pick&&(id.indexOf("m:")===0||mo.ok[id]); });
  h+='<div class="chips" style="margin-top:8px">'+more.map(function(id){ return chip(pickName(id)+" ×",true,'data-smore="'+esc(id)+'"'); }).join("")+'</div>'+
    '<select id="f-smoreadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>'+mo.html.replace(/<optgroup label="Other">.*?<\/optgroup>/,"")+'</select>';
  return {html:h+'<input type="hidden" id="f-run" value="'+esc(launchForm.run)+'">', base:custom||pick.indexOf("m:")===0};
}
function startedSay(){ return launchForm.shareOn?". People with an API key can use it when the model is loaded.":". When the model is loaded, choose Open chat on the Inference page."; }
function serverCount(){ return launchForm.kind==="serve"&&launchForm.shareOn&&launchForm.sv?Math.min(8,Math.max(1,parseInt(launchForm.sv.servers,10)||1)):1; }
/* Who can use the model: only its owner, or people with an API key, who ask for it by a name */
function shareRow(o,sv){
  if(!o.vllm) launchForm.shareOn=false;
  var on=!!launchForm.shareOn;
  return '<div class="srow svwho"><label class="lbl">How will you use it?</label><div class="chips">'+chip("Chat on this dashboard",!on,'data-who="me"')+chip("Share with API keys",on,'data-who="key"'+(o.vllm?"":' disabled title="Needs vLLM, which is not installed here"'))+'</div>'+
    '<div class="sub">Chat on this dashboard: only you use it, in the chat on this page. Share with API keys: people and programs such as VS Code use it through the gateway, and it has no chat here. This cannot be changed once the model is running.</div>'+
    (on?'<div class="svname"><label for="f-share">Share as</label><input id="f-share" class="svin" type="text" maxlength="64" value="'+esc(sv.share||"")+'" placeholder="for example helpdesk" spellcheck="false" autocomplete="off"><label for="f-servers">Servers</label><input id="f-servers" class="svin" type="number" min="1" max="8" step="1" value="'+esc(sv.servers||"1")+'"></div><div class="sub keep">People use this name as the model. '+(serverCount()>1?serverCount()+" jobs start, each on its own nodes, and the gateway shares the requests among them.":"For more requests, add servers: each is a job on its own nodes under the same name.")+' Then start the gateway and create a key on API access.</div>':'')+'</div>'+
    '<div class="srow"><label class="tgl"><input id="f-srestart" class="svin" type="checkbox" role="switch"'+(sv.restart?" checked":"")+'><span class="tgl-t" aria-hidden="true"></span><span>Restart automatically</span></label><div class="sub keep">If the server crashes or its node fails, it starts again, at most twice after a crash. Not after you stop it or its time is up.</div></div>';
}
/* GPUs on each node and how one copy of the model uses them. Copies = GPUs / GPUs per copy; the job always reserves whole nodes. */
function gpuPlan(o,sv){
  var eng=sv.engine||"ray", most=Math.max(1,parseInt(o.gpus_per_node,10)||8), nodes=Math.max(1,parseInt(sv.nodes,10)||1);
  var split=eng==="transformers"||(nodes>1&&eng==="vllm"), def=eng!=="transformers"&&(eng==="ray"||split)?most:1;
  var g=Math.min(most,parseInt(sv.gpus,10)||Math.max(def,parseInt(sv.tp,10)||1)), per=split?g:parseInt(sv.tp,10)||1; if(g%per) per=1;
  return {eng:eng,most:most,nodes:nodes,split:split,def:def,g:g,per:per,copies:split?1:g/per*(eng==="ray"?nodes:1)};
}
function gpuSay(p){
  var n=p.split?p.g*p.nodes:p.per, on=n===1?"1 GPU":n+" GPUs", idle=p.most-p.g;
  return (p.copies>1?p.copies+" copies of the model, "+on+" each: answers more people at the same time.":n>1?"One copy of the model, split over "+on+": for a model too large for one.":"One copy of the model on 1 GPU.")+
    (idle?" The job reserves the whole node, so "+idle+(idle===1?" GPU stays":" GPUs stay")+" unused.":"");
}
function serveGpuRow(o,sv){
  if(sv.engine==="auto") return '<div class="srow"><label class="lbl">GPUs</label><div class="sub">Auto chooses them from the model, the context length and the number of users.</div></div>';
  var p=gpuPlan(o,sv), i, a=[], b=[];
  for(i=1;i<=p.most;i++) a.push('<option value="'+i+'"'+(i===p.g?" selected":"")+'>'+i+(p.most>1&&i===p.most?" (all)":"")+'</option>');
  for(i=1;i<=p.g;i++) if(p.g%i===0) b.push('<option value="'+i+'"'+(i===p.per?" selected":"")+'>'+i+'</option>');
  return '<div class="srow"><label class="lbl" for="f-gpus">GPUs per node</label><div class="svgpu"><select id="f-gpus" class="svin">'+a.join("")+'</select>'+
    (p.split||p.g===1?'':'<label for="f-tp">GPUs per copy</label><select id="f-tp" class="svin">'+b.join("")+'</select>')+'</div>'+
    '<div class="sub">More copies answer more people at the same time. More GPUs per copy fit a larger model.</div><div class="sub keep" id="sv-gpus">'+gpuSay(p)+'</div></div>';
}
/* ---- the setup a model needs: worked out on the server from the model's size (serve_pick.advise), filled in once per model ---- */
function adviceAsk(){
  var p=launchForm.pick||"", m=p==="custom"?(launchForm.mpath||""):p.indexOf("m:")===0?p.slice(2):"";
  if(!p||(p==="custom"&&m.charAt(0)!=="/")) return null;
  var f={kind:"tool",tool:"recommend",serve:true,share:!!launchForm.shareOn}, ctx=(launchForm.sv||{}).ctx; if(m) f.model=m; else f.run=p; if(ctx) f.context_len=ctx; if(launchForm.gpu) f.gpu=launchForm.gpu;
  return f;
}
function loadAdvice(){
  var f=adviceAsk(), key=f?JSON.stringify(f):"", a=launchForm.advice;
  if(!f){ launchForm.advice=null; return; }
  if(a&&a.key===key) return;
  var who=f.model||f.run; if(!a||a.who!==who) launchForm.svOwn=false;      /* another model: its own suggestion may be filled in */
  a=launchForm.advice={key:key,who:who,busy:true};
  postLaunch(f).then(function(x){ if(launchForm.advice!==a) return; a.busy=false; a.data=x.j&&x.j.ok?x.j.data:null; drawAdvice(a); })
    .catch(function(){ if(launchForm.advice===a){ a.busy=false; drawAdvice(a); } });
}
function drawAdvice(a){                          /* it arrives while the form is in use: keep what is typed and where the cursor is */
  if(launchForm.kind!=="serve"||!$("#startbox").open) return;
  var at=document.activeElement, id=at&&at.id, pos=null; try{ pos=at.selectionStart; }catch(e){}
  [].forEach.call(document.querySelectorAll("#startfields .svin"),svRead);
  if(a.data&&!launchForm.svOwn) useAdvice(a.data.use||{engine:"ray",nodes:1,gpus:1});
  renderStart();
  var back=id&&$("#startfields #"+id); if(back){ back.focus(); try{ if(pos!=null) back.setSelectionRange(pos,pos); }catch(e){} }
}
function useAdvice(u){ var sv=launchForm.sv; sv.engine=u.engine==="ray"?"":u.engine; sv.nodes=String(u.nodes); sv.gpus=""; sv.tp=u.nodes>1||u.gpus<2?"":String(u.gpus); sv.four=!!u.four_bit; }
function adviceSay(u,g){ return ENGINES[u.engine]+(u.four_bit?" in 4-bit":"")+" on "+u.nodes+(u.nodes===1?" node":" nodes")+(u.nodes>1?", "+(u.nodes*u.gpus)+" GPUs in all":u.gpus>1?", "+u.gpus+" GPUs for each copy":g>1?", 1 GPU for each copy":""); }
/* What is wrong with the choices in the form, for this model: a sentence, or "" */
function adviceWrong(d,sv){
  var eng=launchForm.shareOn?"vllm":sv.engine||"ray", n=Math.max(1,parseInt(sv.nodes,10)||1), p=gpuPlan(launchForm.opts||{},sv), need;
  if(eng==="auto") return d.use?"":"Nothing installed here can run it.";
  if(eng==="vllm"){
    if(!d.vllm) return d.vllm_problem.charAt(0).toUpperCase()+d.vllm_problem.slice(1)+".";
    if(sv.four) return "";
    need=d.vllm; return n*p.per<need.nodes*need.gpus?"The choices below are too small: vLLM needs "+need.nodes+(need.nodes===1?" node":" nodes")+" with "+need.gpus+(need.gpus===1?" GPU":" GPUs")+(need.nodes>1?" each":" for each copy")+".":"";
  }
  need=sv.four?d.ray_4bit||(d.ray&&{nodes:1,gpus:d.ray.gpus}):d.ray;
  if(!need) return "The choices below do not fit: "+ENGINES[eng]+" keeps a whole copy of the model on one node.";
  return p.per<need.gpus?"The choices below are too small: each copy needs "+need.gpus+" GPUs.":"";
}
function adviceRow(o,sv){
  var a=launchForm.advice; if(!a) return "";
  if(a.busy) return '<div class="srow"><label class="lbl">Suggested setup</label><div class="sub keep">Working out what this model needs …</div></div>';
  var d=a.data, h; if(!d) return "";
  var u=d.use, size="The model takes about "+d.weights_gb+" GB; one node holds "+d.node_gb+" GB.", wrong=adviceWrong(d,sv);
  if(!u) h='<div class="sub keep" style="color:var(--warn)"><b>This model cannot be '+(launchForm.shareOn?"shared":"run")+' here.</b> '+esc(size)+(d.vllm_problem?" To "+(d.ray||d.ray_4bit?"share it":"split it over nodes")+" it needs vLLM, and "+esc(d.vllm_problem)+".":"")+'</div>';
  else {
    var eng=launchForm.shareOn?"vllm":sv.engine||"ray", p=gpuPlan(o,sv), same=eng===u.engine&&(parseInt(sv.nodes,10)||1)===u.nodes&&!!sv.four===!!u.four_bit&&p.per===u.gpus;
    h='<div class="advl"><span><b>'+esc(adviceSay(u,d.gpus_per_node))+'</b></span>'+(same?'<span class="muted">Filled in below</span>':'<button type="button" class="btn small" id="f-advuse">Use it</button>')+'</div><div class="sub keep">'+esc(size)+
      (u.engine==="vllm"&&u.nodes>1&&d.ray_4bit&&!launchForm.shareOn?" In 4-bit it fits on one node, with slightly lower accuracy.":"")+'</div>'+(wrong&&!same?'<div class="sub keep" id="f-advbad" style="color:var(--warn)">'+esc(wrong)+'</div>':'');
  }
  return '<div class="srow svadv"><label class="lbl">Suggested setup'+ti("Worked out from the size of the model and the memory of the GPUs here. It is an estimate: a long context or many people at once need more.")+'</label>'+h+
    (d.own_code&&!sv.trust?'<div class="sub keep">This model runs its own Python code. If you trust it, tick Trust remote code under Advanced settings.</div>':'')+'</div>';
}
function serveRows(o,ckpt){
  var sv=launchForm.sv=launchForm.sv||{engine:"",nodes:"1",gpus:"",tp:"",dtype:"bfloat16",ctx:"",cap:"",users:"",trust:false,four:false};
  if(launchForm.shareOn) sv.engine="vllm";                       /* API keys: vLLM only */
  var eng=sv.engine, ray=eng===""||eng==="ray", big=eng==="vllm", auto=eng==="auto";
  function row(id,label,input,sub){ return '<div class="srow"><label class="lbl" for="'+id+'">'+label+'</label>'+input+'<div class="sub">'+sub+'</div></div>'; }
  function numIn(id,v,ph,min,max){ return '<input id="'+id+'" class="svin" type="number" min="'+min+'" max="'+max+'" step="1" value="'+esc(v)+'" placeholder="'+ph+'" style="width:160px">'; }
  function opt(v,t,dis){ return '<option value="'+v+'"'+(eng===v?" selected":"")+(dis?" disabled":"")+'>'+t+'</option>'; }
  return (ckpt?checkpointRow():'')+shareRow(o,sv)+
    row("f-engine","Inference engine",'<select id="f-engine" class="svin">'+(launchForm.shareOn?opt("vllm","vLLM"):opt("","Ray Serve")+opt("vllm","vLLM"+(o.vllm?"":" (not installed)"),!o.vllm)+opt("transformers","Transformers")+opt("auto","Auto"))+'</select>',
      ray?"One copy of the model per GPU. Supports images, video and audio.":launchForm.shareOn?"Models shared with API keys run on vLLM. It answers many people at once and supports tool calls and token counts.":eng==="vllm"?"High throughput for text. Splits a large model over GPUs and nodes.":eng==="transformers"?"One copy, one request at a time. Use it to check a model loads.":"Chooses the engine from the model, max context length and concurrent users.")+
    row("f-snodes","Nodes",numIn("f-snodes",sv.nodes,"1",1,64),big?"Number of nodes. More than one splits the model over them.":"Number of nodes. More than one spreads the copies over them.")+serveGpuRow(o,sv)+placementRows(o)+
    '<div class="srow"><details id="sv-adv"'+(launchForm.svOpen?" open":"")+'><summary>Advanced settings</summary>'+
    row("f-dtype","Precision",'<select id="f-dtype" class="svin">'+["bfloat16","float16","float32"].map(function(d){return '<option'+(sv.dtype===d?" selected":"")+'>'+d+'</option>';}).join("")+'</select>',"Weight data type. bfloat16 is the default.")+
    row("f-4bit","Quantization",'<label><input id="f-4bit" class="svin" type="checkbox"'+(sv.four?" checked":"")+'> 4-bit</label>',"Less GPU memory, slightly lower accuracy. Uses bitsandbytes.")+
    row("f-sctx","Max context length",numIn("f-sctx",sv.ctx,auto?"4096":"model default",128,4000000),"Longest prompt plus answer, in tokens. Older turns are left out to fit.")+
    row("f-cap","Max output tokens",numIn("f-cap",sv.cap,"1024",16,32768),"Longest answer the server returns, in tokens.")+
    (auto?row("f-users","Concurrent users",numIn("f-users",sv.users,"1",1,100000),"Requests expected at the same time."):"")+
    row("f-trust","Trust remote code",'<label><input id="f-trust" class="svin" type="checkbox"'+(sv.trust?" checked":"")+'> Allow the model\'s own Python code</label>',"Needed only for models that ship custom code.")+'</details></div>';
}
function svRead(el){ var sv=launchForm.sv; if(!sv) return; var k={"f-engine":"engine","f-snodes":"nodes","f-gpus":"gpus","f-tp":"tp","f-dtype":"dtype","f-sctx":"ctx","f-cap":"cap","f-users":"users","f-trust":"trust","f-4bit":"four","f-share":"share","f-servers":"servers","f-srestart":"restart"}[el.id]; if(k) sv[k]=el.type==="checkbox"?el.checked:el.value.trim(); }
function hoursRow(opts,def){
  var cur=launchForm.hours===""?def:launchForm.hours;
  var inChips=opts.some(function(h){ return String(h)===String(cur); });
  return '<div class="chips">'+opts.map(function(h){ return chip(h===""?"Longest allowed":h+" h", String(cur)===String(h), 'data-h="'+h+'"'); }).join("")+
    '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-hours" type="number" min="1" max="'+launchForm.opts.max_hours+'" value="'+(inChips||cur===""?"":cur)+'" placeholder="hours"></div>';
}
/* The help under each field goes into a circled i beside its label, shown on hover or focus: the form stays short. Help that is
   live state (an id), a warning, or that holds its own controls stays where it is, and rows without a control keep their text. */
/* Path boxes (data-path="dir|data|file") suggest folders and files: the usual starting folders when empty, then what is inside the
   folder typed so far. One shared list, filled as you type, so a path is picked instead of copied from a terminal. */
var pathTimer=null, pathAsked="", pathEl=null, pathSel=-1;
/* The page's own list under the box (the browser's datalist popup is dark, huge and opens beside the dialog on some systems). */
function pathPop(){ var p=$("#pathpop"); if(!p){ p=document.createElement("div"); p.id="pathpop"; p.className="pathpop"; p.setAttribute("role","listbox");
  p.addEventListener("mousedown",function(e){ var o=e.target.closest("[data-pv]"); if(!o) return; e.preventDefault(); pickPath(o.getAttribute("data-pv")); }); } return p; }
function hidePaths(){ var p=$("#pathpop"); if(p) p.hidden=true; pathSel=-1; }
function pickPath(v){
  if(!pathEl) return; pathEl.value=v; pathEl.focus(); hidePaths();
  var listBox=pathEl.hasAttribute("data-list");
  pathEl.dispatchEvent(new Event("input",{bubbles:true})); pathEl.dispatchEvent(new Event("change",{bubbles:true}));   /* a folder: its contents come next */
  if(listBox) hidePaths();
}
/* The list is placed from the box's position on the screen, inside the open dialog (or the page), so it sits exactly under the box,
   as wide as the box, and follows it when the dialog scrolls. Above the box when there is no room below. */
function placePaths(){
  var p=$("#pathpop"); if(!p||p.hidden||!pathEl) return;
  var r=pathEl.getBoundingClientRect(), below=innerHeight-r.bottom-12, above=r.top-12, up=below<160&&above>below;
  if(r.bottom<0||r.top>innerHeight){ hidePaths(); return; }
  p.style.left=Math.round(r.left)+"px"; p.style.width=Math.round(r.width)+"px";
  p.style.maxHeight=Math.max(120,Math.min(280,up?above:below))+"px";
  if(up){ p.style.top=""; p.style.bottom=Math.round(innerHeight-r.top+4)+"px"; } else { p.style.bottom=""; p.style.top=Math.round(r.bottom+4)+"px"; }
}
function showPaths(el,paths){
  var p=pathPop(), host=el.closest("dialog")||document.body;
  if(p.parentNode!==host) host.appendChild(p);
  if(!paths.length||document.activeElement!==el){ hidePaths(); return; }
  var q=el.value, ql=q.toLowerCase();
  p.innerHTML=paths.slice(0,200).map(function(it,k){ var v=typeof it==="string"?it:it.v, t=typeof it==="string"?"":(it.t||""), m=q&&v.toLowerCase().indexOf(ql)===0;
    return '<div class="po'+(k===pathSel?' on':'')+'" role="option" data-pv="'+esc(v)+'">'+(m?'<b>'+esc(v.slice(0,q.length))+'</b>'+esc(v.slice(q.length)):esc(v))+(t&&t!==v?'<span class="pt">'+esc(t)+'</span>':'')+'</div>'; }).join("");
  p.classList.toggle("mono",el.hasAttribute("data-path")); p.hidden=false; placePaths();
}
/* Boxes with a list of known values (models, dataset names, aliases, sweep options) use the same list as the path boxes, filtered as
   you type, instead of the browser's own popup. */
function listHints(el){
  var id=el.getAttribute("list")||el.getAttribute("data-list"), dl=id&&document.getElementById(id); if(!dl) return;
  if(el.getAttribute("list")){ el.setAttribute("data-list",id); el.removeAttribute("list"); el.setAttribute("autocomplete","off"); }
  pathEl=el; pathSel=-1;
  var q=el.value.toLowerCase(), items=Array.prototype.map.call(dl.options,function(o){ return {v:o.value,t:o.textContent.trim()}; });
  showPaths(el,items.filter(function(it){ return !q||it.v.toLowerCase().indexOf(q)>=0||it.t.toLowerCase().indexOf(q)>=0; }));
}
window.addEventListener("scroll",placePaths,true); window.addEventListener("resize",placePaths);
function pathHints(el){
  pathEl=el; el.removeAttribute("list"); el.setAttribute("autocomplete","off");
  var q=el.value, kind=el.getAttribute("data-path")||"dir", key=kind+"|"+q; if(key===pathAsked){ return; } pathAsked=key;
  fetch("api/paths?kind="+encodeURIComponent(kind)+"&q="+encodeURIComponent(q),{cache:"no-store"}).then(function(r){ return r.json(); }).then(function(j){
    if(pathAsked!==key) return; pathSel=-1; showPaths(el,j.paths||[]);
  }).catch(function(){});
}
document.addEventListener("focusin",function(e){ var el=e.target; if(!el.matches) return;
  if(el.matches("input[data-path]")){ pathAsked=""; pathHints(el); } else if(el.matches("input[list],input[data-list]")) listHints(el); });
document.addEventListener("focusout",function(e){ if(e.target===pathEl) setTimeout(function(){ if(document.activeElement!==pathEl) hidePaths(); },120); });
document.addEventListener("input",function(e){ var el=e.target; if(!el.matches) return;
  if(el.matches("input[data-path]")){ clearTimeout(pathTimer); pathTimer=setTimeout(function(){ pathHints(el); },180); }
  else if(el.matches("input[data-list]")&&el===pathEl&&e.isTrusted) listHints(el); });
document.addEventListener("keydown",function(e){
  var p=$("#pathpop"); if(!p||p.hidden||e.target!==pathEl) return;
  var os=p.querySelectorAll(".po"); if(!os.length) return;
  if(e.key==="ArrowDown"||e.key==="ArrowUp"){ e.preventDefault(); pathSel=(pathSel+(e.key==="ArrowDown"?1:-1)+os.length)%os.length;
    Array.prototype.forEach.call(os,function(o,k){ o.classList.toggle("on",k===pathSel); }); os[pathSel].scrollIntoView({block:"nearest"}); }
  else if(e.key==="Enter"&&pathSel>=0){ e.preventDefault(); pickPath(os[pathSel].getAttribute("data-pv")); }
  else if(e.key==="Escape"){ e.preventDefault(); e.stopPropagation(); hidePaths(); }
},true);
function ti(t){ return '<span class="tip" tabindex="0" role="button" aria-label="What this means"><b aria-hidden="true">i</b><span class="tipbox" role="tooltip"><span class="tp">'+t+'</span></span></span>'; }
function tipify(root){
  Array.prototype.forEach.call(root.querySelectorAll(".srow,.dlrow"), function(row){
    var lbl=row.querySelector(":scope > label.lbl, :scope > .lbl, :scope > label"); if(!lbl||lbl.querySelector(".tip")) return;
    if(!row.querySelector("input,select,textarea,.chips button")) return;
    var subs=Array.prototype.filter.call(row.querySelectorAll(":scope > .sub"), function(x){
      return !x.id&&!x.className.match(/warn|bad|keep/)&&x.textContent.trim()&&!x.querySelector("input,select,button,textarea,a"); });
    if(!subs.length) return;
    var tip=document.createElement("span"); tip.className="tip"; tip.tabIndex=0; tip.setAttribute("role","button"); tip.setAttribute("aria-label","What this means");
    var box=document.createElement("span"); box.className="tipbox"; box.setAttribute("role","tooltip");
    subs.forEach(function(x){ var p=document.createElement("span"); p.className="tp"; p.innerHTML=x.innerHTML; box.appendChild(p); x.remove(); });
    tip.innerHTML='<b aria-hidden="true">i</b>'; tip.appendChild(box);
    tip.addEventListener("click", function(e){ e.preventDefault(); e.stopPropagation(); });   /* a click on the i never ticks the label's control */
    if(lbl.classList.contains("req")){ var st=document.createElement("span"); st.className="reqs"; st.setAttribute("aria-hidden","true"); st.textContent="*"; lbl.appendChild(st); lbl.classList.add("tipped"); }   /* the star sits by the name, before the i */
    lbl.appendChild(tip);
  });
}
function gpuRow(o){
  var ts=o.gpu_types||[]; if(ts.length<2) return "";
  var cur=launchForm.gpu||o.default_gpu||"";
  return '<div class="srow"><label class="lbl" for="f-gpu">GPU</label><select id="f-gpu" style="min-width:260px;max-width:480px">'+
    ts.map(function(t){ return '<option value="'+esc(t.name)+'"'+(t.name===cur?" selected":"")+'>'+esc(t.label)+(t.gpus_per_node?" · "+t.gpus_per_node+" per node":"")+(t.gpu_mem_gb?" · "+t.gpu_mem_gb+" GB":"")+(t.cpu_arch&&t.cpu_arch!=="x86_64"?" · "+esc(t.cpu_arch):"")+'</option>'; }).join("")+'</select><div class="sub">The kind of GPU the job runs on. Each kind has its own partitions, GPUs per node and memory; the partition list shows only the ones with this GPU.</div></div>';
}
function placementRows(o){
  var parts=[], seen={}, typed=!!gpuType();
  gpuParts().forEach(function(r){ if(!seen[r.partition]){ seen[r.partition]=1; parts.push(r.partition); } });
  if(!typed) ((NP.d&&NP.d.partitions)||[]).forEach(function(r){ if(!seen[r.partition]){ seen[r.partition]=1; parts.push(r.partition); } });
  if(launchForm.part&&!seen[launchForm.part]) parts.push(launchForm.part);
  return gpuRow(o)+'<div class="srow"><label class="lbl" for="f-part">Partition</label><div class="chips"><select id="f-part" style="flex:1;min-width:260px;max-width:480px"><option value="">Automatic, from the node count</option>'+
      parts.map(function(p){ return '<option'+(launchForm.part===p?" selected":"")+'>'+esc(p)+'</option>'; }).join("")+'</select>'+
      '<button class="btn small" id="f-seenodes" type="button" aria-pressed="'+(NP.open?"true":"false")+'">'+(NP.open?"Hide nodes":"See nodes")+'</button></div>'+
      '<div class="sub">Automatic sends the job to the partition made for its size. Pick one to choose yourself; the page refuses a node count the partition does not take.</div></div>'+
    '<div class="srow"><label class="lbl" for="f-nodelist">Run on these nodes</label><input id="f-nodelist" type="text" value="'+esc(launchForm.nodelist||"")+'" placeholder="Any free nodes. Or names, for example gpu001,gpu002 or gpu[001-004]" autocomplete="off">'+
      '<div class="sub">Leave empty and Slurm picks free nodes. Named nodes must belong to the partition; when you name fewer than the node count, Slurm adds the rest. Pick them from See nodes.</div></div>';
}
var NP={open:false,d:null,busy:false,exp:{}};
var PLACED={train:1,serve:1,eval:1};
function jobNodes(){ var k=launchForm.kind; return k==="train"?(parseInt(val("f-nodes"),10)||launchForm.nodes||1):k==="serve"?(parseInt((launchForm.sv||{}).nodes,10)||1):k==="eval"?(parseInt((launchForm.evx||{}).nd,10)||1):1; }
function setJobNodes(n){ var k=launchForm.kind; if(k==="train") launchForm.nodes=n; else if(k==="serve"){ launchForm.sv=launchForm.sv||{}; launchForm.sv.nodes=String(n); } else if(k==="eval"){ launchForm.evx=launchForm.evx||{}; launchForm.evx.nd=String(n); } }
function nodeNames(){ return (launchForm.nodelist||"").split(",").map(function(x){return x.trim()}).filter(Boolean); }
function npLoad(){
  if(NP.busy) return; NP.busy=true; drawNodePane();
  fetch("api/gpus",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){return r.json()}).then(function(d){ NP.d=d; }).catch(function(){ NP.d={partitions:[],error:"The page could not reach the hub."}; })
    .then(function(){ NP.busy=false; drawNodePane(); });
}
function drawNodePane(){
  var el=$("#nodepane"), box=$("#startbox"); if(!el) return;
  var show=NP.open&&!!PLACED[launchForm.kind]; el.hidden=!show; box.classList.toggle("withnodes",show); if(!show) return;
  var top=el.scrollTop, d=NP.d, picked=nodeNames(), n=jobNodes();
  var h='<div class="nphd"><b>Nodes on the cluster</b><button class="btn small" type="button" data-np="refresh">'+(NP.busy?"Refreshing …":"Refresh")+'</button><button class="btn small" type="button" data-np="close">Close</button></div>';
  if(!d){ el.innerHTML=h+'<p class="muted">Asking Slurm …</p>'; return; }
  var rows=(d.partitions||[]).slice(); if(!rows.length){ el.innerHTML=h+'<p class="muted">'+esc(d.error||"No GPU partition found.")+'</p>'; return; }
  var auto=planFor(n), cur=launchForm.part||(auto&&auto.partition)||rows[0].partition;
  var act=rows.filter(function(r){return r.partition===cur})[0]||rows[0], others=rows.filter(function(r){return r!==act});
  var size=function(r){ return r.min_nodes?(r.min_nodes===r.max_nodes?r.min_nodes+" node":r.min_nodes+"–"+r.max_nodes+" nodes"):""; };
  var fits=function(r){ return !r.min_nodes||(n>=r.min_nodes&&n<=r.max_nodes); };
  var nn=act.node_names||{}, free=nn.free||[], gone=(nn.busy||[]).length+(nn.reserved||[]).length+(nn.down||[]).length;
  var xo=function(k,dflt){ return (k in NP.exp?NP.exp[k]:dflt)?" open":""; };
  h+='<div class="npact"><div class="npt"><span class="mono">'+esc(act.partition)+'</span><span class="npstat">'+(launchForm.part?"chosen":"used for "+n+(n===1?" node":" nodes"))+'</span></div>'+
     '<div class="muted">'+act.free_gpus+' of '+act.gpus+' GPUs free'+(size(act)?' · takes '+size(act):'')+(act.up?'':' · down')+'</div>'+
     (free.length?'<details data-npx="free"'+xo("free",true)+'><summary>Free nodes <span class="n">'+free.length+'</span>'+(picked.length?' · '+picked.length+' picked':'')+'</summary><div class="npn">'+
        free.map(function(x){ return '<button type="button" data-np-node="'+esc(x)+'" aria-pressed="'+(picked.indexOf(x)>=0)+'">'+esc(x)+'</button>'; }).join("")+'</div></details>'
       :'<p class="muted">No free node right now. The job waits in the queue until nodes free up.</p>')+
     (gone?'<details data-npx="gone"'+xo("gone",false)+'><summary>Not available <span class="n">'+gone+'</span></summary>'+
        [["Busy",nn.busy],["Reserved",nn.reserved],["Down",nn.down]].filter(function(g){return g[1]&&g[1].length}).map(function(g){ return '<div class="npg">'+g[0]+' '+g[1].length+'</div><div class="npn">'+g[1].map(function(x){return '<span>'+esc(x)+'</span>'}).join("")+'</div>'; }).join("")+'</details>':'')+
     '</div>';
  if(others.length) h+='<div class="npoth"><div class="npg">Other partitions</div>'+others.map(function(r){
     return '<div class="npr'+(fits(r)?'':' nofit')+'"><div><span class="mono">'+esc(r.partition)+'</span><div class="muted">'+r.free_gpus+' of '+r.gpus+' GPUs free'+(size(r)?' · '+size(r):'')+'</div></div><button class="btn small" type="button" data-np-part="'+esc(r.partition)+'">Use</button></div>'; }).join("")+'</div>';
  el.innerHTML=h; el.scrollTop=top;
}
document.addEventListener("toggle",function(e){ var k=e.target.getAttribute&&e.target.getAttribute("data-npx"); if(k) NP.exp[k]=e.target.open; },true);
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("#f-seenodes,[data-np],[data-np-part],[data-np-node]"); if(!b) return;
  if(b.id==="f-seenodes"){ NP.open=!NP.open; if(NP.open&&!NP.d) npLoad(); renderStart(); return; }
  if(b.hasAttribute("data-np")){ if(b.getAttribute("data-np")==="close"){ NP.open=false; renderStart(); } else npLoad(); return; }
  if(b.hasAttribute("data-np-part")){
    var pp=b.getAttribute("data-np-part"), r=((NP.d&&NP.d.partitions)||[]).filter(function(x){return x.partition===pp})[0], n=jobNodes();
    launchForm.part=pp; launchForm.nodelist=""; NP.exp.free=true;
    setJobNodes(r&&r.min_nodes&&(n<r.min_nodes||n>r.max_nodes)?(n<r.min_nodes?r.min_nodes:r.max_nodes):n);
    renderStart(); return;
  }
  var x=b.getAttribute("data-np-node"), l=nodeNames(), at=l.indexOf(x), cur=jobNodes();
  if(at>=0) l.splice(at,1); else l.push(x);
  launchForm.nodelist=l.join(","); var inp=$("#f-nodelist"); if(inp) inp.value=launchForm.nodelist;
  if(!launchForm.part){ var ap=planFor(cur); if(ap){ launchForm.part=ap.partition; var sel=$("#f-part"); if(sel) sel.value=ap.partition; } }
  if(l.length>cur){ setJobNodes(l.length); renderStart(); return; }
  showSum(); drawNodePane();
});
function renderStart(){
  var o=launchForm.opts, k=launchForm.kind, h="";
  launchForm.confirm=false;
  Array.prototype.forEach.call($("#startkind").querySelectorAll(".choice"), function(b){ b.setAttribute("aria-pressed", b.getAttribute("data-k")===k?"true":"false"); });
  var ds=$("#startkind .choice[data-k="+k+"] span"); $("#startdesc").textContent=ds?ds.textContent:"";
  /* One job at a time: the dialog shows only the chosen action, named in its title. The other actions are in the menus at the top. */
  var cb=$("#startkind .choice[data-k="+k+"] b"); $("#startkind").hidden=true; $("#starttitle").textContent=k==="tools"?({recommend:"Estimate resources",export:"Save as full model",clean:"Clean and filter data",split:"Split data",judge:"LLM judge"}[launchForm.tl.tool]||"Tool"):(cb?cb.textContent:"Start a job");
  if(k==="tools") $("#startdesc").textContent=({recommend:"Method, GPUs, nodes and time for a model",export:"Fold the adapter into the base model, as a Hugging Face folder",clean:"Drop broken rows and duplicates, mask personal data",judge:"A stronger model scores the answers, or code tests check them"})[launchForm.tl.tool]||"";
  if(k==="recipe"&&!launchForm.rc.prepOnly){ var vl=launchForm.rc.kind==="multimodal"; $("#starttitle").textContent=vl?"Fine-tune a multimodal model":"Fine-tune a language model"; $("#startdesc").textContent=vl?"A model that reads images, video or audio with text":"A model that reads and writes text"; }
  if(k==="recipe"&&launchForm.rc.prepOnly){ $("#starttitle").textContent="Tokenize data"; $("#startdesc").textContent="Turn raw files into training data"; }
  renderSteps();
  $("#startcheck").hidden=(k==="recipe"&&!!launchForm.rc.prepOnly); $("#startgo").hidden=false;      /* Tokenization has no separate check */
  var note=$("#startnote"); note.hidden=o.enabled; note.textContent=o.reason||"";
  $("#startout").hidden=true; $("#startgo").classList.remove("confirm"); $("#startgo").textContent=goLabel(k);
  if(k==="recipe"){
    h+=recipeForm(o);
  } else if(k==="train"){
    var rs=o.recipes||[], ready=rs.filter(function(r){return r.ready}), shared=rs.filter(function(r){return !r.ready&&r.shared}), blocked=rs.filter(function(r){return !r.ready&&!r.tokenize&&!r.shared});
    var mine=ready; ready=ready.concat(shared);
    if(!ready.some(function(r){return r.file===launchForm.recipe})) launchForm.recipe="";
    h+='<div class="srow"><label class="lbl req" for="f-recipe">Recipe</label>'+(ready.length ?
        '<select id="f-recipe">'+(launchForm.recipe?'':'<option value="" selected disabled>Choose a recipe …</option>')+[["Your recipes",mine],["Ready-made, with the shared model and data",shared]].filter(function(g){return g[1].length}).map(function(g){ return '<optgroup label="'+esc(g[0])+'">'+g[1].map(function(r){return '<option value="'+esc(r.file)+'"'+(r.file===launchForm.recipe?" selected":"")+'>'+esc(recipeName(r.file)+(r.strategy?" · "+r.strategy:""))+'</option>'}).join("")+'</optgroup>'; }).join("")+'</select><div class="sub" id="f-recipe-info"></div><div class="sub">A recipe is the saved list of choices for one training run.</div><button type="button" class="btn small" id="f-newrecipe" style="margin-top:8px">New recipe</button>' :
        '<div class="sub">No recipe is ready yet.</div><button type="button" class="btn small" id="f-newrecipe" style="margin-top:8px">New recipe</button>')+
      (blocked.length?'<div class="sub">'+blocked.length+' more '+(blocked.length>1?"need":"needs")+' editing first (they still have <code>&lt;project&gt;/&lt;username&gt;</code> placeholders): '+blocked.slice(0,3).map(function(r){return esc(recipeName(r.file))}).join(", ")+(blocked.length>3?", …":"")+'</div>':'')+'</div>'+
      '<div class="srow"><label class="lbl">Nodes</label><div class="chips">'+[1,2,4,8,16,32].filter(function(n){return n<=o.max_nodes}).map(function(n){return chip(n,launchForm.nodes===n,'data-n="'+n+'"')}).join("")+
        '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-nodes" type="number" min="1" max="'+o.max_nodes+'" value="'+launchForm.nodes+'"></div><div class="sub">A node is one machine'+(o.gpus_per_node?" with "+o.gpus_per_node+" GPUs":"")+'. More nodes train faster but may wait longer in the queue. One or two is plenty for a first run.</div></div>'+placementRows(o)+
      '<div class="srow"><label class="lbl">Time limit</label>'+hoursRow(["",1,2,6,12,24],"")+'<div class="sub">The job is stopped when this runs out. Checkpoints are saved along the way, so a stopped run can be resumed.</div></div>'+
      '<div class="srow"><label><input id="f-autorestart" type="checkbox"'+(launchForm.autoRestart?" checked":"")+'> Restart automatically if a node fails</label><div class="sub">When a GPU, the network or a node fails, the job is put back in the queue away from that node and continues from its last checkpoint (at most twice). Out-of-memory and recipe mistakes are not restarted.</div></div>';
  } else if(k==="sweep"){
    h+=sweepForm(o);
  } else if(k==="tools"){
    h+=toolsForm(o);
  } else if(k==="resume"){
    h+='<div class="srow"><label class="lbl req">Stopped run</label>'+stoppedList()+'</div><div id="f-resume"></div>';
  } else if(k==="register"){
    h+='<div class="srow"><label class="lbl req">Trained model</label>'+runList()+'</div>';
    if(!launchForm.regname||launchForm.regnameFor!==launchForm.run){ launchForm.regname=slug(runInfo(launchForm.run).name||"model"); launchForm.regnameFor=launchForm.run; }
    var known=(o.models||[]);
    h+='<div class="srow"><label class="lbl req" for="f-name">Registry name</label><input id="f-name" type="text" value="'+esc(launchForm.regname)+'" maxlength="64">'+
       (known.length?'<div class="chips" style="margin-top:8px">'+known.map(function(m){return chip(m.name+" ("+m.versions+(m.versions===1?" version":" versions")+")",launchForm.regname===m.name,'data-name="'+esc(m.name)+'"')}).join("")+'</div><div class="sub">Pick one to add a new version to it.</div>':'<div class="sub">The first version creates the model.</div>')+'</div>'+
       '<div class="srow"><label class="lbl" for="f-alias">Alias (optional)</label><input id="f-alias" type="text" list="f-aliases" value="'+esc(launchForm.alias)+'" maxlength="32" placeholder="a name of your choice, for example the stage it is in">'+
       '<datalist id="f-aliases">'+aliasNames().map(function(a){return '<option value="'+esc(a)+'">'}).join("")+'</datalist>'+
       '<div class="sub">An alias is a label you choose that points at one version; move it to a newer version later. '+(aliasNames().length?"Already in use: "+esc(aliasNames().join(", "))+". ":"")+'Chat and benchmark accept <code>name@alias</code>.</div></div>'+
       '<div class="srow"><label class="lbl" for="f-note">Hand-off note (optional)</label><textarea id="f-note" rows="4" maxlength="2000" style="width:100%" placeholder="What is this model for? Which data was it trained on? Anything the next person should know, such as limits or things it gets wrong.">'+esc(launchForm.note)+'</textarea>'+
       '<div class="sub">Kept with the version in the registry, together with the base model, settings and scores that are filled in for you, so whoever picks it up knows what it is and how to use it.</div></div>';
  } else {
    var cat=(o.model_catalog||[]).filter(function(m){ return k!=="eval"||m.kind!=="multimodal"; }), mp=modelPicker(k,cat), base=mp.base, hasRuns=!base;
    h+='<div class="srow"><label class="lbl req">'+(k==="eval"?"Models":"Model")+'</label>'+mp.html+'</div>'+(k==="serve"?'<div id="advbox"></div>':'');
    if(k==="eval") h+='<div class="srow"><label class="lbl req">Tests</label><div class="chips">'+testChips(o)+'</div>'+
        '<div style="margin-top:8px"><input id="f-more" type="text" placeholder="other test names, separated by commas"></div>'+evTd(o)+
        (launchForm.own.open?'<div data-own="1" style="margin-top:12px"><div class="subhead">Add a test of your own</div><div><div class="sub">It becomes a test you can tick above and use on any model.</div>'+
          '<div class="chips" style="margin-top:8px">'+chip("Questions and answers",launchForm.own.kind!=="text",'data-ownk="qa"')+chip("Held-out test data",launchForm.own.kind==="text",'data-ownk="text"')+'</div>'+
          (launchForm.own.kind==="text"?ownTestPicks():'')+
          '<input id="f-tname" type="text" value="'+esc(launchForm.own.name)+'" placeholder="name of the test, for example my_support_questions" style="margin-top:8px">'+
          '<input id="f-tdata" data-path="data" type="text" value="'+esc(launchForm.own.data)+'" placeholder="/scratch/<project>/<username>/data/my_test.jsonl" style="margin-top:6px">'+
          '<div class="chips" style="margin-top:8px">'+(launchForm.own.kind==="text"?'<span class="muted">Scored on how well the model predicts the held-out text: perplexity and bits per byte, lower is better.</span>':'<label class="muted">Question field <input id="f-tq" type="text" value="'+esc(launchForm.own.q)+'" style="width:110px"></label><label class="muted">Answer field <input id="f-ta" type="text" value="'+esc(launchForm.own.a)+'" style="width:110px"></label>')+
          '<button class="btn small" id="f-tgo" type="button">Add the test</button></div></div></div>':'')+
        '<div class="sub">The test data must be downloaded once: <code>python -m bhaskera.launcher.evaluate prepare --tasks &lt;names&gt;</code></div></div>'+
      '<div class="srow"><label class="lbl" for="f-limit">Examples per test</label><div class="chips">'+chip("200 · quick check",launchForm.quick&&!launchForm.limitOwn,'data-q="1"')+chip("All · full test",!launchForm.quick&&!launchForm.limitOwn,'data-q="0"')+
      '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-limit" type="number" min="1" max="100000" step="1" value="'+esc(launchForm.limitOwn||"")+'" placeholder="number"></div>'+
      '<div class="sub">How many questions of each test to ask. Fewer is quicker but the score is rougher; all gives the score you can quote.</div></div>';
    h+='<div class="srow"><label class="lbl">Stop after</label>'+hoursRow([1,2,4,8],o.default_hours||2)+'</div>'+(k==="eval"?evRes(o)+placementRows(o):"")+
       (k==="serve"?serveRows(o,hasRuns&&!base):'<div class="srow"><details open><summary>More options</summary><label><input id="f-samples" type="checkbox" checked> Keep every answer, to review the mistakes afterwards</label><label><input id="f-4bit" type="checkbox"> Load the model in 4-bit (as QLoRA trained it)</label><label><input id="f-skipbase" type="checkbox"'+(launchForm.skipBase?" checked":"")+'> Only the tuned model: skip the base model (quicker, but nothing to compare with)</label><label>Examples shown in each question <input id="f-shots" type="number" min="0" max="50" value="'+esc(launchForm.shots)+'" placeholder="test default" style="width:110px"></label>'+evExtra(o)+'</details></div>');
  }
  if(k==="serve"&&launchForm.sv){ loadAdvice(); h=h.replace('<div id="advbox"></div>',function(){ return '<div id="advbox">'+adviceRow(o,launchForm.sv)+'</div>'; }); }
  $("#startfields").innerHTML=h; tipify($("#startfields")); fillInfo(); showSum(); drawNodePane();
  var none = k==="recipe" ? false : k==="tools" ? ((launchForm.tl.tool==="export"||launchForm.tl.tool==="judge")&&!(o.runs||[]).length) : k==="sweep" ? !(o.recipes||[]).some(function(r){return r.ready}) : k==="train" ? !(o.recipes||[]).some(function(r){return r.ready}) : k==="resume" ? !(o.stopped||[]).length : k==="eval" ? !launchForm.evalSel.length : k==="serve" ? !launchForm.pick : !(o.runs||[]).length;
  $("#startcheck").disabled=$("#startgo").disabled=!o.enabled||launchForm.busy||none;
  if(k==="resume") loadResume();
}
function setTuningLr(t){ var full=t==='full'; if(full&&['5e-5','1e-4','2e-4'].indexOf(launchForm.rc.lr)>=0) launchForm.rc.lr='1e-5'; if(!full&&['5e-6','1e-5','2e-5'].indexOf(launchForm.rc.lr)>=0) launchForm.rc.lr='1e-4'; }
function cacheLabel(c){ return (c.data_version?c.data_version.name+" v"+c.data_version.version+(c.data_version.status==="changed"?" (changed) · ":" · "):"")+c.name+" · "+(c.model||"?")+" · sequence "+(c.seq_len||"?")+" · "+(c.rows!=null?Number(c.rows).toLocaleString()+" rows":""); }
function modelFamily(n){ return String(n||"").replace(/\/+$/,"").split("/").pop().split(/-\d/)[0].toLowerCase(); }
function pairedVal(r,va,caches){                  /* the validation data that belongs with the chosen training data: its _val twin, else data
                                                     of the same model family and length; none rather than data made for another model */
  var tc=caches.filter(function(c){return c.path===r.train})[0], cand=va.filter(function(c){return c.path!==r.train});
  if(!tc&&!r.model) return (cand[0]||{}).path||"";
  var twin=r.train&&/_train\/?$/.test(r.train)?r.train.replace(/_train(\/?)$/,"_val$1"):"";
  var hit=cand.filter(function(c){return twin&&c.path===twin})[0];
  var fam=function(c){ return sameFamily(c.model,(tc&&tc.model)||r.model); };
  hit=hit||cand.filter(function(c){return fam(c)&&tc&&c.seq_len&&c.seq_len===tc.seq_len})[0]||cand.filter(fam)[0];
  return hit?hit.path:"";
}
function sameFamily(a,b){ return !a||!b||modelFamily(a)===modelFamily(b); }
function cacheOptions(list,sel,none,other,model){
  if(model){                                   /* data made for this model's family first; the rest apart, since a different tokenizer is refused */
    var opt=function(c){ return '<option value="'+esc(c.path)+'"'+(!other&&c.path===sel?" selected":"")+'>'+esc(cacheLabel(c))+'</option>'; };
    var fit=list.filter(function(c){return sameFamily(c.model,model)}), rest=list.filter(function(c){return !sameFamily(c.model,model)});
    return (none?'<option value="">none (no evaluation during training)</option>':(!sel&&!other?'<option value="" selected disabled>Choose the training data …</option>':''))+
      (fit.length?'<optgroup label="Prepared for this model\'s family">'+fit.map(opt).join("")+'</optgroup>':"")+
      (rest.length?'<optgroup label="Prepared for other models">'+rest.map(opt).join("")+'</optgroup>':"")+
      '<option value="__other"'+(other?" selected":"")+'>Another folder (type its path) …</option>';
  }
  var group=function(items,label){ return items.length?'<optgroup label="'+label+'">'+items.map(function(c){ return '<option value="'+esc(c.path)+'"'+(!other&&c.path===sel?" selected":"")+'>'+esc(cacheLabel(c))+'</option>'; }).join("")+'</optgroup>':""; };
  var sh=list.filter(function(c){return c.shared}), mine=list.filter(function(c){return !c.shared});
  return (none?'<option value="">none (no evaluation during training)</option>':(!sel&&!other?'<option value="" selected disabled>Choose the training data …</option>':''))+(sh.length&&mine.length?group(sh,"Shared on this cluster")+group(mine,"Yours"):list.map(function(c){ return '<option value="'+esc(c.path)+'"'+(!other&&c.path===sel?" selected":"")+'>'+esc(cacheLabel(c))+'</option>'; }).join(""))+
    '<option value="__other"'+(other?" selected":"")+'>Another folder (type its path) …</option>';
}
/* More training data beside the first: each with its share of the training. r.mix = [{path, other, typed, weight}] */
function mixPath(m){ return m.other?(m.typed||"").trim():m.path; }
function mixName(p){ var c=((launchForm.opts||{}).caches||[]).filter(function(x){return x.path===p})[0]; return c&&c.name?c.name:String(p||"").split("/").filter(Boolean).pop()||"…"; }
function mixAll(r){ return [{path:r.trainOther?r.trainPath:r.train,weight:r.trainWeight}].concat((r.mix||[]).map(function(m){ return {path:mixPath(m),weight:m.weight}; })); }
function mixSay(r){
  var all=mixAll(r), given=all.filter(function(m){return String(m.weight||"").trim()!==""});
  if(all.some(function(m){return !m.path})) return "Choose the added data.";
  if(!given.length) return "Every row is read once an epoch, so a larger dataset counts for more. Fill in the shares to decide it yourself.";
  if(given.length<all.length) return "Give every dataset a share, or leave them all empty.";
  if(all.some(function(m){return !(parseFloat(m.weight)>0)})) return "A share is a number above 0.";
  var sum=all.reduce(function(a,m){return a+parseFloat(m.weight)},0);
  return "The model learns from "+all.map(function(m){ return Math.round(1000*parseFloat(m.weight)/sum)/10+"% "+mixName(m.path); }).join(", ")+". A small dataset is read again as often as its share needs.";
}
function mixRows(r,tr){
  var more=r.mix||[], add='<button class="btn small" type="button" data-mixadd="1">Add another dataset</button>';
  if(!more.length) return '<div class="srow">'+add+'</div>';
  var box=function(id,v,what){ return '<input id="'+id+'" type="text" inputmode="decimal" value="'+esc(v||"")+'" placeholder="share" aria-label="Share of '+esc(what)+'" style="width:84px;flex:none;height:32px;min-height:0;padding-top:0;padding-bottom:0">'; };
  return '<div class="srow"><label class="lbl">Mixed training data</label>'+
    '<div style="display:flex;gap:8px;align-items:center;margin-bottom:8px"><div style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'+esc(mixName(r.trainOther?r.trainPath:r.train))+'</div>'+box("f-mixw",r.trainWeight,"the first dataset")+'<span style="width:72px;flex:none"></span></div>'+
    more.map(function(m,i){ var oth=m.other||!tr.length;
      return '<div style="display:flex;gap:8px;align-items:flex-start;margin-bottom:8px"><div style="flex:1;min-width:0">'+(tr.length?'<select id="f-mix'+i+'" data-mixsel="'+i+'" aria-label="Added dataset '+(i+1)+'">'+cacheOptions(tr,m.path,false,oth,r.model)+'</select>':"")+
        (oth?'<input id="f-mixp'+i+'" data-mixtyped="'+i+'" data-path="dir" type="text" value="'+esc(m.typed||"")+'" placeholder="/path/to/the/tokenised/training/folder"'+(tr.length?' style="margin-top:8px"':"")+'>':"")+'</div>'+
        box("f-mixw"+i,m.weight,"added dataset "+(i+1))+'<button class="btn small" type="button" data-mixdel="'+i+'" style="width:72px;flex:none">Remove</button></div>'; }).join("")+
    '<div class="sub keep" id="f-mixsay">'+esc(mixSay(r))+'</div><div class="sub">Train on several datasets in one run. All of them must be tokenised for this model with the same sequence length. The shares are relative: 70 and 30 mean the same as 7 and 3.</div>'+add+'</div>';
}
function modelOptions(cat,sel,other){
  var none=(!sel&&!other)?'<option value="" selected disabled>Choose a model …</option>':'';
  var item=function(m){ return '<option value="'+esc(m.path)+'"'+(!other&&m.path===sel?" selected":"")+'>'+esc(m.name+" · "+(m.kind==="multimodal"?"multimodal":"text")+(m.size_gb?" · "+m.size_gb+" GB":"")+(m.custom_code?" · own code":""))+'</option>'; };
  var sh=cat.filter(function(m){return m.group==="shared"}), mine=cat.filter(function(m){return m.group!=="shared"});
  return none+(sh.length?'<optgroup label="Shared on this cluster">'+sh.map(item).join("")+'</optgroup>':"")+(mine.length?'<optgroup label="Yours">'+mine.map(item).join("")+'</optgroup>':"")+
    '<option value="__other"'+(other?" selected":"")+'>Another folder (type its path) …</option>';
}
function aliasNames(){ var out=[]; (launchForm.opts.models||[]).forEach(function(m){ (m.aliases||[]).forEach(function(a){ if(out.indexOf(a)<0) out.push(a); }); }); return out; }
function methodOk(o,m,kind){ var x=(o.methods||{})[m]; return !!x&&(x.kinds||["text","multimodal"]).indexOf(kind)>=0; }
function det(r,key,title,body){ return '<div class="srow"><details data-od="'+key+'"'+(r.open[key]?" open":"")+'><summary>'+title+'</summary>'+body+'</details></div>'; }
function settingRow(f,v){
  var h=f.help?esc(f.help):"", d=f.default===null||f.default===undefined?"":(typeof f.default==="object"?JSON.stringify(f.default):String(f.default)), id="s-"+f.key, ctl;
  if(f.type==="bool") ctl='<select data-set="'+esc(f.key)+'"><option value="">default ('+esc(d)+')</option><option value="true"'+(v==="true"?" selected":"")+'>true</option><option value="false"'+(v==="false"?" selected":"")+'>false</option></select>';
  else ctl='<input type="text" data-set="'+esc(f.key)+'" value="'+esc(v||"")+'" placeholder="'+(d===""?(f.optional?"not set":"empty"):"default "+esc(d))+'">';
  return '<div class="setrow" data-find="'+esc((f.key+" "+(f.help||"")).toLowerCase())+'"><div class="setkey"><code>'+esc(f.name)+'</code><span class="muted"> '+esc(f.type==="text-or-list"?"text or list":f.type)+'</span></div>'+ctl+(h?'<div class="sub">'+h+'</div>':"")+'</div>';
}
function allSettings(o,r){
  if(!r.open.all) return '<div class="sub">Every option of a recipe, with what it does. Leave a box empty to keep the value above.</div>';
  var n=Object.keys(r.settings).length;
  return '<div class="sub">Every option of a recipe. Leave a box empty to keep the value the recipe above sets; what you type here wins. <span id="f-setcount">'+(n?n+" changed":"")+'</span></div>'+
    '<input id="f-rfind" type="search" placeholder="Search the options, for example learning, offload, video" style="margin:8px 0">'+
    '<div id="f-setlist">'+(o.schema||[]).map(function(g){
      return '<div class="setgroup" data-section="'+esc(g.section)+'"><div class="settitle">'+esc(g.section)+'</div>'+g.fields.map(function(f){ return settingRow(f,r.settings[f.key]); }).join("")+'</div>';
    }).join("")+'</div>';
}
function customForm(o,r){
  var st=o.starters||[], rs=(o.recipes||[]).filter(function(x){return !x.tokenize});
  var opts='<option value="">Start from …</option>'+(st.length?'<optgroup label="Starters shipped with ExaAI">'+st.filter(function(x){return !x.tokenize}).map(function(x){return '<option value="starter:'+esc(x.file)+'"'+(r.base==="starter:"+x.file?" selected":"")+'>'+esc(x.label)+'</option>'}).join("")+'</optgroup>':"")+
    (rs.length?'<optgroup label="Your recipes">'+rs.map(function(x){return '<option value="recipe:'+esc(x.file)+'"'+(r.base==="recipe:"+x.file?" selected":"")+'>'+esc(recipeName(x.file))+'</option>'}).join("")+'</optgroup>':"");
  return '<div class="srow"><label class="lbl" for="f-rbase">The recipe</label><div class="chips"><select id="f-rbase">'+opts+'</select><button class="btn small" id="f-rload" type="button">Load it here</button></div>'+
    '<textarea id="f-ryaml" rows="16" spellcheck="false" style="width:100%;margin-top:8px;font-family:var(--mono,monospace);font-size:13px" placeholder="model:\n  name: /path/to/model\ndata:\n  tokenized_path: /path/to/cache\ntraining:\n  max_steps: 300 …">'+esc(r.yaml)+'</textarea>'+
    '<div class="sub">The whole recipe as YAML. A starter or recipe loaded here is saved under your name above, with its own run name and checkpoint folder. Fill every <code>&lt;project&gt;</code> placeholder before saving.</div></div>';
}
function recipeForm(o){
  var r=launchForm.rc, caches=o.caches||[], tr=caches.filter(function(c){return c.side!=="val"}), va=caches.filter(function(c){return c.side!=="train"});
  if(!r.trainOther&&r.train&&!caches.some(function(c){return c.path===r.train})) r.train="";      /* nothing is chosen for the user */
  if(!r.valOther&&r.val&&!caches.some(function(c){return c.path===r.val})) r.val="";
  var cat=o.model_catalog||[], prep0=!!r.prepOnly;
  var cm0=cat.filter(function(m){return m.path===r.model})[0]; if(cm0&&!prep0) r.kind=cm0.kind;
  var mode=r.dataMode||(caches.length?"ready":"raw");
  if(!r.valOther&&launchForm.rcValTouched!==true) r.val=r.train?pairedVal(r,va,caches):"";   /* validation follows the training data the user picked */   /* validation follows the training data, unless the user chose it */
  var methods=Object.keys(o.methods||{}).filter(function(m){return !r.kind?methodOk(o,m,"text")||methodOk(o,m,"multimodal"):methodOk(o,m,r.kind)});
  if(r.method&&methods.indexOf(r.method)<0) r.method="";
  var multi=r.kind==="multimodal", custom=!r.prepOnly&&r.method==="custom", prep=!!r.prepOnly;
  if(prep) mode="raw"; else mode="ready";
  var h=(prep?'<div class="srow"><label class="lbl req" for="f-rpname">Name</label><input id="f-rpname" type="text" value="'+esc(r.pname||"")+'" maxlength="61" placeholder="my-data"><div class="sub keep nametaken" id="f-rpwarn"'+(pnameTaken(r.pname)?'':' hidden')+'>'+esc(pnameWarn(r.pname))+'</div></div><div class="sec">The model</div>':
    '<div class="srow intro"><b>What is a recipe?</b> It is the saved list of choices for one training run: which model to teach, which examples to teach it with, and for how long. You make it once here, then <b>Train</b> runs it on the cluster. Unsure about a choice? Leave it as it is: the defaults suit a first run.</div>'+(gpuRow(o)?'<div class="sec">The GPU</div>'+gpuRow(o):'')+'<div class="sec">The model</div><div class="srow half"><label class="lbl req" for="f-rname">Name of the recipe</label><input id="f-rname" type="text" value="'+esc(r.name)+'" maxlength="61" placeholder="my-run"><div class="sub">A short name for this run. It is the file name: <code>recipes/'+esc(r.name||"name")+'.yaml</code>.</div></div>')+
    (prep?'<div class="srow"><label class="lbl req">Kind of model</label><div class="chips">'+chip("Language model",r.kind==="text",'data-kind="text"')+chip("Multimodal model (images, video, audio)",multi,'data-kind="multimodal"')+'</div><div class="sub">A language model reads and writes text. A multimodal model also looks at images, video or audio.</div></div>':"")+   /* training: language and vision-language models have forms of their own */
    (multi?'<div class="srow"><label class="lbl req">The data holds</label><div class="chips">'+["image","video","audio"].map(function(m){return chip(m,r.mods.indexOf(m)>=0,'data-mod="'+m+'"')}).join("")+'<span class="muted">besides text</span></div></div>':"")+
    (prep?"":'<div class="srow"><label class="lbl req">Method</label><div class="chips">'+methods.map(function(m){return chip(o.methods[m].label+(m===(multi?"fsdp":"qlora")?" · start here":""),r.method===m,'data-method="'+m+'"')}).join("")+'</div><div class="sub">'+esc((o.methods[r.method]||{}).about||"")+'</div><div class="sub">The method decides how the model is spread over the GPUs. If you are new, keep the one marked start here.</div></div>'+
    (r.method==="custom"?"":'<div class="srow"><label class="lbl">What to train</label><div class="chips">'+chip("A small add-on (LoRA)",r.tuning!=="full",'data-tuning="lora"')+chip("The whole model (full fine-tune)",r.tuning==="full",'data-tuning="full"')+'</div>'+
      '<div class="sub">'+(r.tuning==="full"?"Trains every weight of the model. It can learn more, but it needs far more GPU memory (every weight, its gradient and the optimizer state) and disk for the checkpoints, so use FSDP2 or HSDP on several nodes. The result stays in the checkpoints: Chat, Benchmark and Register on this page need an adapter, so they are not offered for a full fine-tune yet. Needs a smaller learning rate, which is set for you.":
        "LoRA keeps the model as it is and trains a small add-on on top: far less memory and disk, and the usual choice. QLoRA does the same on a model squeezed to 4 bits.")+'</div></div>')+
    /* named right after choosing what is trained: an adapter or a whole model */
    '<div class="srow"><label class="lbl" for="f-rsave">'+(r.tuning==="full"?"Name of the trained model":"Name of the adapter")+'</label><input id="f-rsave" type="text" value="'+esc(r.save)+'" maxlength="61" placeholder="'+esc(r.name||"same as the recipe")+'" spellcheck="false" autocomplete="off">'+
      '<div class="sub">Used for the checkpoint folder and the MLflow run. Empty: the recipe name.</div></div>');
  if(custom){ h+='<div class="sec">The recipe</div>'+customForm(o,r); }
  else {
    var typed=r.modelOther||!cat.length||(r.model&&!cat.some(function(m){return m.path===r.model}));
    h+='<div class="srow"><label class="lbl req" for="f-rmodelsel">'+(prep?"Model whose tokenizer to use":"Base model")+'</label>'+(cat.length?'<select id="f-rmodelsel">'+modelOptions(cat,r.model,typed)+'</select>':"")+
      (typed?'<input id="f-rmodel" data-path="dir" type="text" value="'+esc(r.model)+'" placeholder="/path/to/'+(multi?"Qwen3-VL-8B-Instruct":"Qwen3-14B")+'"'+(cat.length?' style="margin-top:8px"':"")+'>':"")+
      '<div class="sub">The model you want to teach. Pick one shared on this cluster, or type the path of your own Hugging Face model folder. It has to be on disk already: the machines that run training have no internet.</div>'+
      (prep?"":'<div style="margin-top:8px"><button class="btn small" type="button" data-reco="1"'+(r.reco&&r.reco.busy?" disabled":"")+'>'+(r.reco&&r.reco.busy?"Working it out …":"Suggest a setup for this model")+'</button></div>')+
      (r.reco&&r.reco.err?'<div class="sub" style="color:var(--bad)">'+esc(r.reco.err)+'</div>':"")+
      (r.reco&&r.reco.data?'<div class="startnote" style="margin-top:8px"><b>Suggested and filled in below:</b> '+esc(r.reco.say)+' <span class="muted">'+esc(r.reco.data.reasons&&r.reco.data.reasons[0]||"")+'</span>'+(r.reco.data.nodes?'<div class="muted" style="margin-top:4px">Use about '+esc(r.reco.data.nodes)+(r.reco.data.nodes===1?" node":" nodes")+' when you train it.</div>':"")+'</div>':"")+
      ((cat.filter(function(m){return m.path===r.model&&m.custom_code})[0])?'<div class="sub"><b>This model comes with its own code</b> (the Param models do), so the recipe turns on <code>trust_remote_code</code>. Only use model folders you trust.</div>':"")+'</div>';
    h+='<div class="sec">'+(prep?"Your files":"The data")+'</div>';
    if(mode==="ready"){
      var trOther=r.trainOther||!tr.length, vaOther=r.valOther;
      var trSel=caches.filter(function(c){return c.path===r.train})[0];
      h+='<div class="srow half"><label class="lbl req" for="f-rtrain">Training data</label>'+(tr.length?'<select id="f-rtrain">'+cacheOptions(tr,r.train,false,trOther,r.model)+'</select>':"")+
         (trOther?'<input id="f-rtrain-path" data-path="dir" type="text" value="'+esc(r.trainPath)+'" placeholder="/path/to/the/tokenised/training/folder"'+(tr.length?' style="margin-top:8px"':"")+'>':"")+
         (trSel&&!sameFamily(trSel.model,r.model)?'<div class="sub keep" style="color:var(--warn)">Made for '+esc(trSel.model)+'. It does not fit this model if the tokenizers differ.</div>':"")+
         '<div class="sub">The examples the model learns from, already turned into numbers.'+(tr.length?"":" None was found in the usual places: type the folder, or prepare your files first.")+'</div></div>'+mixRows(r,tr)+
         '<div class="srow half"><label class="lbl" for="f-rval">Validation data</label><select id="f-rval">'+cacheOptions(va,r.val,true,vaOther,r.model)+'</select>'+
         (vaOther?'<input id="f-rval-path" data-path="dir" type="text" value="'+esc(r.valPath)+'" placeholder="/path/to/the/tokenised/validation/folder" style="margin-top:8px">':"")+
         '<div class="sub">Examples kept aside to check progress. The model never learns from them, so a better score here means it is really improving. Optional.</div></div>'+
         '<div class="srow"><button class="btn small" type="button" data-prepnew="1">Prepare new data</button></div>';
    } else {
        var fl=multi?["chatml","llava","caption","vqa","transcription","openai"]:["chatml","alpaca","sharegpt","prompt_completion","dolly","qa","scored_response","tool_calling","reasoning"];
      if(r.raw.format&&fl.indexOf(r.raw.format)<0) r.raw.format="";
      var pickedPics=((pathOpts&&pathOpts.datasets)||[]).some(function(d){ var v=d.versions[0]; return v&&v.layout==="image_folder"&&(d.name+" v"+v.version)===r.raw.pick; });
      var savedRaw=((pathOpts&&pathOpts.datasets)||[]).map(function(d){ return {name:d.name,v:d.versions[0]}; }).filter(function(x){ return x.v&&x.v.kind!=="tokenized"; });
      var rkey=function(x){ return x.name+" v"+x.v.version; };
      var rtrain=function(x){ return (x.v.parts&&x.v.parts.train)||x.v.path; };
      var rawCustom=!savedRaw.some(function(x){ return rtrain(x)===r.raw.train&&rkey(x)===r.raw.pick; });
      if(savedRaw.length) h+='<div class="srow"><label class="lbl">Saved data</label><div class="chips">'+savedRaw.map(function(x){ return chip(rkey(x),!rawCustom&&rkey(x)===r.raw.pick,'data-rawpick="'+esc(rtrain(x))+'" data-rawval="'+esc((x.v.parts&&x.v.parts.val)||"")+'" data-rawkey="'+esc(rkey(x))+'" data-rawlay="'+esc(x.v.layout||"")+'" title="'+esc(x.v.path)+(x.v.parts?" · "+partsText(x.v.parts):"")+'"'); }).join("")+chip("Custom path",rawCustom&&(r.raw.pick==="custom"||!!r.raw.train),'data-rawpick=""')+'</div></div>';
      h+='<div class="srow"><label class="lbl" for="f-rawtrain">Files</label>'+
         '<div class="flab req">Training</div><input id="f-rawtrain" data-path="data" type="text" value="'+esc(r.raw.train)+'" placeholder="/path/to/train.jsonl">'+
         '<div class="flab">Validation <span class="muted">(optional)</span></div><input id="f-rawval" data-path="data" type="text" value="'+esc(r.raw.val)+'" placeholder="/path/to/validation.jsonl">'+
         (multi?'<div class="flab">Media folder <span class="muted">(optional)</span></div><input id="f-rawmedia" data-path="dir" type="text" value="'+esc(r.raw.media)+'" placeholder="the folder the image, video or audio paths are relative to">':"")+
         '<div class="sub">JSONL, JSON, CSV, TSV, Parquet or Arrow; one example per row'+(multi?", with the paths of its images, video or audio":"")+'.</div></div>'+
         (pickedPics?'<div class="srow"><label class="lbl req">Format</label><div class="note-card">Pictures in class folders. Each picture becomes one example: the picture, the question &ldquo;What is in this picture?&rdquo;, and its class name as the answer.</div></div>':
         '<div class="srow"><label class="lbl req">Format</label><div class="chips">'+fl.map(function(f){return chip(f,r.raw.format===f,'data-fmt="'+f+'"')}).join("")+'</div>'+
         (multi?'<div class="sub">'+({chatml:"messages whose content is a list of parts (image, video, audio, text)",llava:"a media column and conversations from human / gpt, with &lt;image&gt; markers",caption:"a media column and a caption",vqa:"a media column, a question and an answer",transcription:"an audio column and its transcript",openai:"OpenAI-style messages with image_url, video_url or audio_url parts"}[r.raw.format]||"")+'.</div>':
           '<div class="sub">How the columns of your file are laid out. chatml: a list of messages with roles.</div>')+'</div>')+
         '<div class="srow half"><label class="lbl" for="f-rawseq">Sequence length</label><input id="f-rawseq" type="number" min="128" value="'+esc(r.raw.seq)+'" placeholder="'+(multi?"1280":"4096")+'"><div class="sub">The longest example kept, in tokens. Recipes that use this data train at the same length.</div></div>';
    }
    if(prep) return h;
    h+='<div class="sec">The training</div><div class="srow"><label class="lbl">How long</label><div class="chips">'+["100","300","1000","3000"].map(function(s){return chip(s+" steps",r.steps===s,'data-steps="'+s+'"')}).join("")+
       '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rsteps" type="number" min="1" value="'+(["100","300","1000","3000"].indexOf(r.steps)<0?esc(r.steps):"")+'" placeholder="steps"></div><div class="sub">One step teaches the model one batch of examples. 100 to 300 steps is a quick trial; use 1000 or more for a real run.</div></div>'+
       '<div class="srow half"><label class="lbl">Learning rate</label><div class="chips">'+(r.tuning==="full"?[["5e-6","5e-6"],["1e-5","1e-5 (usual)"],["2e-5","2e-5"]]:[["5e-5","5e-5"],["1e-4","1e-4 (usual)"],["2e-4","2e-4"]]).map(function(x){return chip(x[1],r.lr===x[0],'data-lr="'+x[0]+'"')}).join("")+
         '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rlr" type="text" inputmode="decimal" value="'+((r.tuning==="full"?["5e-6","1e-5","2e-5"]:["5e-5","1e-4","2e-4"]).indexOf(r.lr)<0?esc(r.lr):"")+'" placeholder="e.g. 3e-5" style="width:100px" spellcheck="false" autocomplete="off"></div><div class="sub">How big each learning step is. The usual value suits most runs; try a lower one if the loss jumps around.</div></div>'+
       (r.tuning==="full"?"":'<div class="srow half"><label class="lbl">LoRA rank</label><div class="chips">'+["8","16","32"].map(function(x){return chip(x,r.rank===x,'data-rank="'+x+'"')}).join("")+
         '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rrank" type="number" min="1" max="512" value="'+(["8","16","32"].indexOf(r.rank)<0?esc(r.rank):"")+'" placeholder="e.g. 64" style="width:96px"></div><div class="sub">Instead of changing the whole model, LoRA trains a small add-on. A larger rank can learn more and uses a little more memory.</div></div>')+
       '<div class="srow"><label class="lbl">Checkpoints</label><div class="chips">'+chip("Save them",r.ckpt!=="off"||r.tuning==="full",'data-ckpt="on"')+(r.tuning==="full"?"":chip("Do not save",r.ckpt==="off",'data-ckpt="off"'))+
         ((r.ckpt==="off"&&r.tuning!=="full")?"":'<span class="muted" style="margin:0 4px 0 8px"></span><label class="muted">every <input id="f-revery" type="number" min="1" value="'+esc(r.every)+'" placeholder="auto" style="width:90px"> steps</label>'+
           '<label class="muted">keep the newest <input id="f-rkeep" type="number" min="0" value="'+esc(r.keep)+'" placeholder="3" style="width:70px"></label>')+'</div>'+
         ((r.ckpt==="off"&&r.tuning!=="full")?"":'<div class="chips" style="margin-top:8px"><label class="muted" style="flex:1">Save them in <input id="f-rckdir" data-path="dir" type="text" value="'+esc(r.ckdir)+'" placeholder="default: checkpoints/ in your run folder" spellcheck="false" autocomplete="off" style="width:100%"></label></div>')+
         '<div class="sub">'+((r.ckpt==="off"&&r.tuning!=="full")?"Nothing is saved while training, so a run that stops cannot be continued with Resume; it has to start again. Only the final adapter is kept.":
           "A checkpoint is the saved state of the run, so one that stops can continue from it with Resume. Older ones are deleted so that only the newest few stay. "+(r.tuning==="full"?"Each one holds every weight and the optimizer state, about five times the size of the model (an estimate: around 140 GB for a 14B model), so keep few and use a large disk.":"Each one holds only the trained add-on and its optimizer state (about 1 GB for a 14B model).")+" (0 keeps all.) Home folders fill up fast on a cluster: give a folder on a large disk (for example under /scratch) in Save them in. The recipe gets its own folder inside it, and Check first tells you whether there is room.")+'</div></div>'+
       (r.method==="ddp"&&r.tuning!=="full"?'<div class="srow"><label class="lbl">Parallelism extras</label><div class="chips">'+
         '<label class="muted">Expert parallelism: share the experts over <input id="f-rep" type="number" min="1" value="'+esc(r.ep)+'" placeholder="1" style="width:70px"> GPUs</label>'+
         '<label class="muted">Context parallelism <span class="chip">experimental</span>: cut each sequence over <input id="f-rcp" type="number" min="1" value="'+esc(r.cp)+'" placeholder="1" style="width:70px"> GPUs</label></div>'+
         '<div class="sub"><b>Expert parallelism</b> is for mixture-of-experts models (Qwen3-30B-A3B, for example): each GPU of a group holds part of the experts. Measured on Qwen3-30B-A3B on two A100s: 34.6 GB per GPU instead of 61.6 GB, steps about twice as fast, the same loss. '+
         '<b>Context parallelism</b> is for very long sequences of dense text models that do not fit otherwise: it saves memory (Qwen3-14B at 8,192 tokens: 41 GB per GPU instead of 55 GB) but is slower. Use one of the two, not both; the number must divide the GPUs of the job. Leave 1 for neither.</div></div>':"")+
       det(r,"more","More options",'<div class="chips" style="margin-top:8px">'+
         '<label class="muted">Batch size <input id="f-rbatch" type="number" min="1" value="'+esc(r.batch)+'" placeholder="auto"></label>'+
         '<label class="muted">Gradient accumulation <input id="f-raccum" type="number" min="1" value="'+esc(r.accum)+'" placeholder="1"></label>'+
         '<label class="muted">Evaluate every <input id="f-revals" type="number" min="0" value="'+esc(r.evals)+'" placeholder="auto"> steps</label>'+
         (r.method==="hsdp"?'<label class="muted">GPUs per shard group <input id="f-rhsdp" type="number" min="0" value="'+esc(r.hsdp)+'" placeholder="one node"></label>':"")+
         (r.method==="pipeline"?'<label class="muted">Stages <input id="f-rstages" type="number" min="2" value="'+esc(r.stages)+'" placeholder="4"></label><label class="muted">Micro-batches <input id="f-rmicro" type="number" min="1" value="'+esc(r.micro)+'" placeholder="2 x stages"></label>':"")+'</div>'+
         '<div class="sub">Batch size: examples each GPU handles per step. Gradient accumulation: gather several batches before each update.  Evaluate every: how often to check against the validation data.</div>'+
         (r.method==="hsdp"||r.method==="pipeline"?'<div class="sub">'+(r.method==="hsdp"?"The shard group must divide the number of GPUs you start with.":"The number of GPUs must divide by the stages.")+' The check on the Train page tells you if it does not.</div>':""));
  }
  h+='<div class="sec">'+(custom?"Settings on top":"More")+'</div>'+det(r,"all","All settings ("+((o.schema||[]).reduce(function(n,g){return n+g.fields.length},0))+" options)",allSettings(o,r));
  return h;
}
var SWEEP_OPTIONS=["training.lr","lora.r","lora.alpha","lora.dropout","training.batch_size","training.grad_accum_steps","training.max_steps","training.weight_decay","training.warmup_steps","data.seq_len"];
function sweepValue(t){
  t=t.trim(); var m=t.match(/^(uniform|loguniform|int)\s+(\S+)\s+(\S+)$/); if(m){ var o={}; o[m[1]]=[Number(m[2]),Number(m[3])]; return o; }
  if(t==="true") return true; if(t==="false") return false;
  if(/^-?\d+(\.\d+)?([eE][-+]?\d+)?$/.test(t)) return Number(t);
  return t;
}
function sweepParams(){
  var out={}, random=launchForm.sw.mode==="random";
  launchForm.sw.rows.forEach(function(r){
    var k=r.k.trim(), v=r.v.trim(); if(!k||!v) return;
    if(random&&/^(uniform|loguniform|int)\s/.test(v)){ out[k]=sweepValue(v); return; }
    out[k]=v.split(",").map(sweepValue).filter(function(x){return x!==""});
  });
  return out;
}
function sweepCount(){
  var p=sweepParams(), keys=Object.keys(p); if(!keys.length) return 0;
  if(launchForm.sw.mode==="random") return parseInt(launchForm.sw.trials,10)||0;
  return keys.reduce(function(n,k){ return n*(Array.isArray(p[k])?p[k].length:1); },1);
}
function sweepForm(o){
  var sw=launchForm.sw, rs=(o.recipes||[]).filter(function(r){return r.ready});
  if(!rs.some(function(r){return r.file===launchForm.recipe})) launchForm.recipe="";
  var rows=sw.rows.map(function(r,i){
    return '<div class="chips" style="margin-bottom:6px"><input type="text" data-swk="'+i+'" list="f-swopts" value="'+esc(r.k)+'" placeholder="training.lr" style="width:190px">'+
      '<input type="text" data-swv="'+i+'" value="'+esc(r.v)+'" placeholder="5e-5, 1e-4, 2e-4" style="flex:1;min-width:180px"><button class="btn small" type="button" data-swdel="'+i+'">Remove</button></div>';
  }).join("");
  return '<div class="srow"><label class="lbl req" for="f-recipe">Base recipe</label>'+(rs.length?
      '<select id="f-recipe">'+(launchForm.recipe?'':'<option value="" selected disabled>Choose a recipe …</option>')+rs.map(function(r){return '<option value="'+esc(r.file)+'"'+(r.file===launchForm.recipe?" selected":"")+'>'+esc(recipeName(r.file))+'</option>'}).join("")+'</select><div class="sub">Every trial is this recipe with the values below changed.</div>':
      '<div class="sub">No recipe is ready yet. Use <b>Create recipe</b> in the Start menu first.</div>')+'</div>'+
    '<div class="srow"><label class="lbl req" for="f-swname">Sweep name</label><input id="f-swname" type="text" value="'+esc(sw.name)+'" maxlength="48" placeholder="sweep-1"><div class="sub">The trials are called <code>'+esc(sw.name||"name")+'-01</code>, <code>-02</code> … and share the tag group = the name, so MLflow shows them side by side.</div></div>'+
    '<div class="srow"><label class="lbl req">Options to try</label>'+rows+'<datalist id="f-swopts">'+SWEEP_OPTIONS.map(function(x){return '<option value="'+x+'">'}).join("")+'</datalist>'+
      '<button class="btn small" type="button" id="f-swadd"'+(sw.rows.length>=6?" disabled":"")+'>Add an option</button>'+
      '<div class="sub">The option as written in a recipe (for example <code>training.lr</code>, <code>lora.r</code>) and the values to try, separated by commas. A mistyped option is refused before anything is queued.</div></div>'+
    '<div class="srow"><label class="lbl">Which combinations</label><div class="chips">'+chip("Every combination (grid)",sw.mode==="grid",'data-swmode="grid"')+chip("A random sample",sw.mode==="random",'data-swmode="random"')+
      (sw.mode==="random"?'<input id="f-swtrials" type="number" min="1" max="64" value="'+esc(sw.trials)+'" style="width:80px"><span class="muted">trials</span>':'')+'</div>'+
      '<div class="sub">'+(sw.mode==="grid"?"Grid tries every combination of the values: two options with 3 and 2 values make 6 trials.":"A random sample draws that many combinations. A value can also be a range: <code>loguniform 1e-5 1e-3</code>, <code>uniform 0 0.1</code> or <code>int 4 64</code>.")+'</div></div>'+
    '<div class="srow"><label class="lbl">Nodes per trial</label><div class="chips">'+[1,2,4,8,16].filter(function(n){return n<=o.max_nodes}).map(function(n){return chip(n,launchForm.nodes===n,'data-n="'+n+'"')}).join("")+
      '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-nodes" type="number" min="1" max="'+o.max_nodes+'" value="'+launchForm.nodes+'"></div><div class="sub">Each trial is its own job on this many nodes; they run when the queue has room.</div></div>'+
    '<div class="srow"><label class="lbl">Time limit per trial</label>'+hoursRow(["",1,2,6,12,24],"")+'</div>';
}
function goLabel(k){ return k==="register"?"Register":k==="recipe"?(launchForm.rc.prepOnly?"Start tokenization":"Create recipe"):k==="sweep"?"Queue the trials":k==="tools"&&launchForm.tl.tool==="recommend"?"Estimate":"Start"; }
function toolsForm(o){
  var t=launchForm.tl, h='';
  if(t.tool==="recommend"){
    h+='<div class="srow"><label class="lbl req" for="f-tmodel">Model</label><input id="f-tmodel" type="text" list="f-tmodels" value="'+esc(t.model||"")+'" placeholder="a model folder, or a name such as Qwen3-14B">'+
       '<datalist id="f-tmodels">'+(o.model_catalog||[]).map(function(m){ return '<option value="'+esc(m.path)+'">'+esc(m.name)+'</option>'; }).join("")+'</datalist>'+
       '<div class="sub">Answers here, in a few seconds: the training method, how to split the model over GPUs, the nodes and a starting recipe, from the model size, the GPU memory and the benchmarks.</div></div>'+
       '<div class="srow"><label class="lbl" for="f-ttokens">Training tokens, in billions (optional)</label><input id="f-ttokens" type="number" min="0.001" step="any" value="'+esc(t.tokensB||"")+'" placeholder="e.g. 1.2" style="width:140px"><div class="sub">1 means one billion tokens: the dataset size times the epochs. Adds an estimate of the training time.</div></div>';
  } else if(t.tool==="export"){
    h+='<div class="srow"><label class="lbl req">Trained model</label>'+runList()+'</div>'+
       '<div class="srow"><label class="lbl" for="f-tname">Folder name</label><input id="f-tname" type="text" value="'+esc(t.name||"")+'" placeholder="my-model-full" maxlength="64"><div class="sub">Written to <code>exports/&lt;name&gt;</code> in your run folder: an ordinary Hugging Face model folder with the adapter added in, ready for vLLM or to share. Runs as a CPU job.</div></div>';
  } else if(t.tool==="clean"||t.tool==="split"){
    var saved=((pathOpts&&pathOpts.datasets)||[]).map(function(d){ return {name:d.name,v:d.versions[0]}; }).filter(function(x){ return x.v&&x.v.kind!=="tokenized"&&x.v.status!=="missing"; });
    var key=function(x){ return x.name+" v"+x.v.version; };
    var onSaved=saved.some(function(x){ return x.v.path===t.input&&key(x)===t.pick; }), custom=!onSaved&&(t.pick==="custom"||!!t.input);   /* nothing chosen until the user picks */
    h+='<div class="srow"><label class="lbl req">Data</label><div class="chips">'+saved.map(function(x){ return chip(key(x),t.input===x.v.path&&key(x)===t.pick,'data-tpick="'+esc(x.v.path)+'" data-tkey="'+esc(key(x))+'" data-tlay="'+esc(x.v.layout||"")+'" title="'+esc(x.v.path)+'"'); }).join("")+chip("Custom path",custom,'data-tpick=""')+'</div>'+
       (saved.length?'':'<div class="sub">No saved datasets yet: download one under Datasets, or give a path.</div>')+'</div>'+
       '<div class="srow"'+(custom?'':' hidden')+'><label class="lbl req" for="f-tinput">Data file or folder</label><input id="f-tinput" data-path="data" type="text" value="'+esc(t.input||"")+'" placeholder="/scratch/<project>/<username>/data/train.parquet"><div class="sub">JSONL, JSON, CSV, TSV, Parquet, Arrow or plain text, also .gz.</div></div>'+
       (t.tool==="split"?splitFields(t):
       '<div class="srow"><label class="lbl req">Layout</label><div class="chips">'+["chatml","alpaca","sharegpt","prompt_completion","text"].concat(["dolly","qa","tool_calling","reasoning"].indexOf(t.format)>=0?[t.format]:[]).map(function(f){ return chip(f,t.format===f,'data-tfmt="'+f+'"'); }).join("")+'</div></div>'+
       '<div class="srow"><label class="lbl" for="f-tname">Output name</label><input id="f-tname" type="text" value="'+esc(t.name||"")+'" placeholder="&lt;data folder&gt;-cleaned" maxlength="64"><div class="sub">Written to <code>data/clean/&lt;name&gt;.jsonl</code> and registered under that name in Datasets. Unreadable rows, rows without an answer and duplicates are removed, and the text is repaired.</div></div>'+
       '<div class="srow"><label><input id="f-tpii" type="checkbox"'+(t.pii?" checked":"")+'> Hide personal data: e-mails, phone numbers, card, Aadhaar and social security numbers, IP addresses, passwords and keys</label></div>');
  } else {
    h+='<div class="srow"><label class="lbl req">Trained model</label>'+runList()+'</div>'+
       '<div class="srow"><label class="lbl req">What to do</label><div class="chips">'+chip("Compare with the base model",t.mode==="pairwise",'data-tmode="pairwise"')+chip("Score each answer 1-10",t.mode==="rubric",'data-tmode="rubric"')+chip("Run code tests",t.mode==="code",'data-tmode="code"')+'</div>'+
       '<div class="sub">'+(t.mode==="code"?"Your model writes code for small tasks and the code is run against tests, in a locked-down sandbox.":"A stronger model reads the answers and decides. Both models run in one job on one node (two GPUs).")+'</div></div>'+
       (t.mode!=="code"?'<div class="srow"><label class="lbl req" for="f-tjudge">Judge model</label><select id="f-tjudge">'+(t.judge?'':'<option value="" selected disabled>Choose a judge model …</option>')+(o.model_catalog||[]).filter(function(m){return m.kind!=="multimodal"}).map(function(m){ return '<option value="'+esc(m.path)+'"'+(m.path===t.judge?" selected":"")+'>'+esc(m.name+(m.size_gb?" · "+m.size_gb+" GB":""))+'</option>'; }).join("")+'</select><div class="sub">Pick a model clearly stronger than the one being tested.</div></div>':"")+
       '<div class="srow"><label class="lbl" for="f-tfile">Questions (optional)</label><input id="f-tfile" type="text" value="'+esc(t.file||"")+'" placeholder="a JSONL file; empty: the sample that comes with ExaAI"></div>'+
       '<div class="srow"><label class="lbl" for="f-tlimit">How many</label><input id="f-tlimit" type="number" min="1" value="'+esc(t.limit||"")+'" placeholder="all" style="width:110px"></div>';
  }
  return h;
}
function splitFields(t){
  if(t.test==null) t.test=2; var noTest=Number(t.test)===0;
  var pct=function(id,v,lbl,tip){ return '<label class="lbl" for="'+id+'">'+lbl+'</label><div class="chips"><input id="'+id+'" type="number" min="0" max="49" step="0.5" value="'+esc(v)+'" style="width:90px"><span class="muted">%</span></div><div class="sub">'+tip+'</div>'; };
  return '<div class="srow half">'+pct("f-tval",t.val!=null?t.val:2,"Validation","Checked during training: eval loss, the best checkpoint and early stopping.")+'</div>'+
    '<div class="srow half"><label class="lbl" for="f-ttogg">Test</label><div class="chips" style="min-height:40px;align-items:center"><label class="tgl"><input type="checkbox" role="switch" id="f-ttogg"'+(noTest?"":" checked")+'><span class="tgl-t" aria-hidden="true"></span><span>'+(noTest?"No test part":"Keep a test part")+'</span></label>'+
      (noTest?"":'<input id="f-ttest" type="number" min="0.5" max="49" step="0.5" value="'+esc(t.test)+'" style="width:90px;margin-left:8px" aria-label="Test share"><span class="muted">%</span>')+'</div>'+
      '<div class="sub">'+(noTest?"Only training and validation files are written.":"Held out: training never reads it. Score the finished model on it under Evaluation.")+'</div></div>'+
    '<div class="srow"><label class="lbl" for="f-tname">Output name</label><input id="f-tname" type="text" value="'+esc(t.name||"")+'" placeholder="&lt;data&gt;-split" maxlength="64"><div class="sub">Written to <code>data/split/&lt;name&gt;/</code> as train.jsonl, validation.jsonl and test.jsonl, and registered under that name in Datasets. The same seed gives the same split every time.</div></div>'+
    '<div class="srow"><label class="lbl" for="f-tseed">Seed</label><input id="f-tseed" type="number" min="0" value="'+esc(t.seed!=null?t.seed:0)+'" style="width:110px"></div>';
}
function slug(t){ return String(t).toLowerCase().replace(/[^a-z0-9_.-]+/g,"-").replace(/^[^a-z0-9]+/,"").slice(0,64)||"model"; }
function stoppedList(){
  var rs=launchForm.opts.stopped||[];
  if(!rs.length) return '<div class="sub">No run has stopped half way.</div>';
  if(!rs.some(function(r){return r.run_id===launchForm.run})) launchForm.run="";
  return '<select id="f-runsel" class="runsel" aria-label="Run to resume">'+(launchForm.run?'':'<option value="" selected disabled>Choose a stopped run …</option>')+rs.map(function(r){
    var full=runInfo(r.run_id);
    return '<option value="'+esc(r.run_id)+'"'+(r.run_id===launchForm.run?" selected":"")+'>'+esc(r.name+(full.started?" · "+ago(full.started):"")+" · "+r.status.toLowerCase())+'</option>';
  }).join("")+'</select>';
}
function loadResume(){
  var run=launchForm.run, box=$("#f-resume"); if(!box||!run) return;
  box.innerHTML='<div class="sub">Looking at what the run left behind …</div>'; launchForm.rinfo=null; launchForm.step=0;
  api("api/resume?run="+encodeURIComponent(run),{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){
    if(launchForm.run!==run||launchForm.kind!=="resume") return; launchForm.rinfo=r.j; showResume();
  }).catch(function(){ if($("#f-resume")) $("#f-resume").innerHTML='<div class="sub">The page could not reach the hub.</div>'; });
}
function showResume(){
  var box=$("#f-resume"), i=launchForm.rinfo; if(!box||!i) return;
  if(i.error){ box.innerHTML='<div class="sub" style="color:var(--bad)">'+esc(i.error)+'</div>'; return; }
  if(!i.resumable){ box.innerHTML='<div class="sub" style="color:var(--bad)">Cannot be resumed: '+esc(i.why)+'</div>'; $("#startcheck").disabled=$("#startgo").disabled=true; showSum(); return; }
  var steps=(i.steps||[]).slice(-6).reverse();
  box.innerHTML='<div class="srow"><div class="sub">'+esc(i.recipe)+' · '+i.nodes+(i.nodes===1?" node":" nodes")+' · '+i.hours+' h · checkpoints at step'+(i.steps.length>1?"s ":" ")+esc(i.steps.join(", "))+(i.max_steps?" of "+esc(i.max_steps):"")+'</div></div>'+
    '<div class="srow"><label class="lbl">Continue from</label><div class="chips">'+steps.map(function(s,k){ return chip(k===0?"Latest (step "+s+")":"Step "+s, (launchForm.step||i.latest)===s, 'data-step="'+s+'"'); }).join("")+'</div>'+
    '<div class="sub">An earlier step is for going back before a problem such as a loss spike. The checkpoints after it are set aside, not deleted.</div></div>'+
    '<div class="srow"><label class="lbl">Nodes and time</label><div class="chips"><input id="f-nodes" type="number" min="1" max="'+launchForm.opts.max_nodes+'" value="'+i.nodes+'"><span class="muted">nodes</span> <input id="f-hours" type="number" min="1" max="'+launchForm.opts.max_hours+'" value="'+i.hours+'"><span class="muted">hours</span></div>'+
    '<div class="sub">The recipe is read again when the job starts: change it first to change something, for example a lower learning rate.</div></div>';
  $("#startcheck").disabled=$("#startgo").disabled=!launchForm.opts.enabled; showSum();
}
function fillInfo(){
  var el=$("#f-recipe-info"); if(!el) return;
  var r=(launchForm.opts.recipes||[]).filter(function(x){return x.file===val("f-recipe")})[0];
  el.textContent=r?[r.model,r.method,r.strategy].filter(Boolean).join(" · "):"";
}
function showSum(){
  var el=$("#startsum"); if(!el) return; var o=launchForm.opts, g=o.gpus_per_node, bits=[], warn=false;
  el.hidden=false;
  if(launchForm.kind==="recipe"&&launchForm.rc.prepOnly){ el.textContent=""; el.hidden=true; return; }
  if(launchForm.kind==="recipe"){
    var rc=launchForm.rc; el.className="ssum"; var lab=[(o.methods&&o.methods[rc.method]?o.methods[rc.method].label:""),(rc.kind==="multimodal"?"multimodal":""),(rc.tuning==="full"?"all weights":"")].filter(Boolean).join(", ");
    var tc=(o.caches||[]).filter(function(c){return c.path===rc.train})[0], mname=(rc.model||"").split("/").filter(Boolean).pop()||"the model";
    if((rc.mix||[]).length) tc=mixAll(rc).reduce(function(a,m){ var c=(o.caches||[]).filter(function(x){return x.path===m.path})[0]; return a&&c&&c.rows!=null?{rows:a.rows+c.rows}:null; },{rows:0});
    el.textContent=rc.method==="custom"?"Saves the recipe exactly as you wrote it. Nothing runs until you start it with Train from a saved recipe.":"Saves a recipe that teaches "+mname+(tc&&tc.rows!=null?" with "+Number(tc.rows).toLocaleString()+" examples":"")+" for "+rc.steps+" steps"+(lab?" ("+lab+")":"")+". Nothing runs yet: start it with Train from a saved recipe."; return;
  }
  if(launchForm.kind==="sweep"){
    var nt=sweepCount(), sn=parseInt(val("f-nodes"),10)||launchForm.nodes, cap=o.starts_per_hour||12; el.className="ssum"+(nt>cap?" warn":"");
    el.textContent=nt+(nt===1?" trial":" trials")+" · "+sn+(sn===1?" node":" nodes")+" each"+(g?" · "+nt*sn*g+" GPUs if all run at once":"")+(nt>cap?" · the page starts at most "+cap+" jobs an hour: use fewer trials, or the terminal":""); return;
  }
  if(launchForm.kind==="register"){
    var rr=runInfo(launchForm.run); el.className="ssum"; el.textContent=rr.name?"Registers the adapter of "+rr.name+" as a new version"+(launchForm.alias?", and points "+launchForm.alias+" at it":""):""; return;
  }
  if(launchForm.kind==="resume"){
    var ri=launchForm.rinfo; if(!ri||!ri.resumable){ el.className="ssum"; el.textContent=""; return; }
    var rn=parseInt(val("f-nodes"),10)||ri.nodes, rp=planFor(rn);
    bits.push("from step "+(launchForm.step||ri.latest)); bits.push(rn+(rn===1?" node":" nodes")+(g?" · "+(rn*g)+" GPUs":""));
    var rq=null; if(rp){ bits.push(rp.partition); var rs=slotsFor(rp.partition); if(rs){ rq=slotBits(rs,1,bits); warn=rq.refuse||rq.queue; } }
    el.className="ssum"+(warn?" warn":""); el.textContent=bits.join("  ·  ")+slotSay(rq); return;
  }
  var n=launchForm.kind==="train"?(parseInt(val("f-nodes"),10)||0):jobNodes();
  if(!n){ el.className="ssum"; el.textContent=""; return; }
  var p=planFor(n);
  if(PLACED[launchForm.kind]&&launchForm.part) p=gpuParts().filter(function(r){return r.partition===launchForm.part})[0]||{partition:launchForm.part};
  var ne=launchForm.kind==="serve"?serverCount()+(launchForm.serveMore||[]).length:launchForm.kind==="eval"?Math.max(1,launchForm.evalSel.length):1;
  bits.push((ne>1?ne+" jobs of ":"")+n+(n===1?" node":" nodes")+(g?" · "+(n*g)+" GPUs":"")+(ne>1?" each":""));
  var sq=null; if(p){ bits.push(p.partition); var sl=slotsFor(p.partition); if(sl){ sq=slotBits(sl,ne,bits); warn=sq.refuse||sq.queue; } }
  var hrs=launchForm.hours===""?(p&&p.max_hours?p.max_hours:""):launchForm.hours;
  if(launchForm.kind==="train") bits.push(hrs?"up to "+hrs+" h":"time limit of the partition");
  else bits.push((launchForm.hours||o.default_hours||2)+" h at most"+(launchForm.kind==="serve"?"; loading takes a few minutes":""));
  el.className="ssum"+(warn?" warn":""); el.textContent=bits.join("  ·  ")+slotSay(sq);
}
function tasksValue(){
  var t=Object.keys(launchForm.tasks).filter(function(k){return launchForm.tasks[k]}), more=val("f-more").split(",").map(function(x){return x.trim()}).filter(Boolean);
  return t.concat(more).join(",");
}
function formData(action){
  var f={action:action,kind:launchForm.kind};
  if(launchForm.kind==="recipe"){
    var r=launchForm.rc; f.name=r.name; f.method=r.method; if(((launchForm.opts||{}).gpu_types||[]).length>1&&(launchForm.gpu||(launchForm.opts||{}).default_gpu)) f.gpu=launchForm.gpu||launchForm.opts.default_gpu; f.model_kind=r.kind; if(r.kind==="multimodal") f.modalities=r.mods;
    f.settings=r.settings; if(r.method==="ddp"&&r.tuning!=="full"){ if(r.ep&&r.ep!=="1") f.expert_parallel=r.ep; if(r.cp&&r.cp!=="1") f.context_parallel=r.cp; }
    if(r.method==="custom"){ f.yaml=r.yaml; f.copy=r.copy; }
    else {
      f.model=r.model; f.train_cache=r.trainOther?r.trainPath:r.train; if((r.mix||[]).length){ f.train_weight=String(r.trainWeight||"").trim(); f.mix=r.mix.map(function(m){ return {path:mixPath(m),weight:String(m.weight||"").trim()}; }); } f.val_cache=r.valOther?r.valPath:r.val; f.steps=r.steps; f.lr=r.lr; f.rank=r.rank; f.tuning=r.tuning;
      if(r.batch) f.batch_size=r.batch; if(r.accum) f.grad_accum=r.accum; if(r.every) f.save_every_steps=r.every; f.checkpoints=r.tuning==="full"?true:r.ckpt!=="off"; if(r.keep!=="") f.keep_last_n=r.keep; if(r.ckdir.trim()) f.checkpoint_dir=r.ckdir.trim(); if((r.save||"").trim()) f.save_name=r.save.trim(); if(r.evals!=="") f.eval_steps=r.evals;
      if(r.method==="hsdp"&&r.hsdp!=="") f.hsdp_shard_size=r.hsdp; if(r.method==="pipeline"){ if(r.stages) f.stages=r.stages; if(r.micro) f.microbatches=r.micro; }
    }
  }
  else if(launchForm.kind==="sweep"){ f.recipe=val("f-recipe"); f.name=launchForm.sw.name; f.nodes=val("f-nodes"); f.hours=val("f-hours")||launchForm.hours; f.mode=launchForm.sw.mode; if(launchForm.sw.mode==="random") f.trials=launchForm.sw.trials; f.params=sweepParams(); }
  else if(launchForm.kind==="register"){ f.run=val("f-run"); f.name=val("f-name"); f.alias=launchForm.alias; f.note=launchForm.note; }
  else if(launchForm.kind==="resume"){ f.run=launchForm.run; f.step=launchForm.step||""; f.nodes=val("f-nodes"); f.hours=val("f-hours"); }
  else if(launchForm.kind==="train"){ f.recipe=val("f-recipe"); f.nodes=val("f-nodes"); if(launchForm.gpu) f.gpu=launchForm.gpu; if(launchForm.part) f.partition=launchForm.part; if(nodeNames().length) f.nodelist=nodeNames().join(","); f.hours=val("f-hours")||launchForm.hours; if($("#f-autorestart")) f.auto_restart=$("#f-autorestart").checked; }
  else if(launchForm.kind==="tools"){
    var t=launchForm.tl; f.kind="tool"; f.tool=t.tool;
    if(t.tool==="recommend"){ f.model=val("f-tmodel"); var tb=parseFloat(val("f-ttokens")); t.tokensB=val("f-ttokens"); if(tb>0) f.tokens=String(Math.max(1,Math.round(tb*1e9))); }
    else if(t.tool==="export"){ f.run=val("f-run"); if(val("f-tname")) f.name=val("f-tname"); }
    else if(t.tool==="clean"){ f.input=val("f-tinput"); f.format=t.format; f.mask_pii=$("#f-tpii").checked; if(val("f-tname")) f.name=val("f-tname"); }
    else if(t.tool==="split"){ f.input=val("f-tinput"); t.val=val("f-tval"); t.test=$("#f-ttest")?val("f-ttest"):0; t.seed=val("f-tseed"); f.val=t.val; f.test=t.test; f.seed=t.seed; if(val("f-tname")) f.name=val("f-tname"); }
    else { f.run=val("f-run"); f.mode=t.mode; if(t.mode!=="code") f.judge_model=val("f-tjudge"); if(val("f-tfile")) f.file=val("f-tfile"); if(val("f-tlimit")) f.limit=val("f-tlimit"); }
  }
  else { var pk=launchForm.kind==="eval"?(launchForm.evalSel[0]||""):(launchForm.pick==="custom"?"m:"+val("f-mpath"):launchForm.pick||""); if(pk.indexOf("m:")===0) f.model=pk.slice(2); else f.run=pk||val("f-run"); f.hours=val("f-hours")||launchForm.hours||String(launchForm.opts.default_hours||2); f.four_bit=!!($("#f-4bit")&&$("#f-4bit").checked); if(launchForm.kind==="serve"&&$("#f-ckpt")&&$("#f-ckpt").value) f.checkpoint=parseInt($("#f-ckpt").value,10); if(launchForm.kind==="serve"&&launchForm.sv){ var sv=launchForm.sv; f.engine=sv.engine||"ray"; if(launchForm.shareOn&&(sv.share||"").trim()) f.share=sv.share.trim(); if(sv.restart) f.auto_restart=true; f.four_bit=!!sv.four; if(parseInt(sv.nodes,10)>1) f.nodes=sv.nodes; if(f.engine!=="auto"&&(sv.gpus||sv.tp)){ var gp=gpuPlan(launchForm.opts,sv); f.gpus=gp.g; if(!gp.split&&gp.per>1) f.tensor_parallel=gp.per; } if(sv.dtype&&sv.dtype!=="bfloat16") f.dtype=sv.dtype; if(sv.ctx) f.context_len=sv.ctx; if(sv.cap) f.max_answer=sv.cap; if(sv.users) f.users=sv.users; if(sv.trust) f.trust_remote_code=true; }
    if(launchForm.kind==="eval"){ f.tasks=tasksValue(); f.limit=launchForm.limitOwn?String(launchForm.limitOwn):(launchForm.quick?"200":""); f.samples=$("#f-samples").checked; f.skip_base=$("#f-skipbase").checked; if($("#f-shots").value.trim()!=="") f.num_fewshot=$("#f-shots").value.trim(); var X=launchForm.evx||{}; if(X.bs) f.batch_size=X.bs; if(X.dt&&X.dt!=="bfloat16") f.dtype=X.dt; if(parseInt(X.gp,10)>1) f.gpus=X.gp; if(X.td) f.tasks_dir=X.td; if(parseInt(X.nd,10)>1) f.nodes=X.nd; }
    if(launchForm.kind==="eval"||launchForm.kind==="serve"){ if(launchForm.gpu) f.gpu=launchForm.gpu; if(launchForm.part) f.partition=launchForm.part; if(nodeNames().length) f.nodelist=nodeNames().join(","); } }
  return f;
}
function showResult(cls,title,body,cmd){
  var o=$("#startout"); o.hidden=false; o.className="result "+cls; o.innerHTML="<b>"+esc(title)+"</b>"+(body?"\n"+esc(body):"")+(cmd?cmdLine(cmd,"The same from a terminal"):""); o.scrollIntoView({block:"nearest"});
}
/* The shell line behind an action, to copy into a terminal or a script. */
function cmdLine(cmd,label){ return '<div class="cmdl">'+(label?'<span class="cmdh">'+esc(label)+'</span>':'')+'<code>'+esc(cmd)+'</code><button type="button" class="btn small ghost" data-copycmd="'+esc(cmd)+'">Copy</button></div>'; }
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("[data-copycmd]"); if(b){ copyText(b.getAttribute("data-copycmd"),"Command copied.",b); } });
function toast(msg,o){ o=o||{}; var t=$("#toast"); t.textContent=msg;
  if(o.check){ t.innerHTML='<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg><span></span>'; t.lastChild.textContent=msg; } t.hidden=false; t.classList.toggle("busy",!!o.busy); clearTimeout(toast.t); clearInterval(toast.tick); if(!o.sticky) toast.t=setTimeout(function(){ t.hidden=true; t.classList.remove("busy"); },o.ms||6000); }
/* A message that stays, with a spinner and the seconds so far, until done() replaces it: the person always sees that something is happening. */
function busyToast(text){ var t0=Date.now(), iv=null, show=function(){ var s=Math.round((Date.now()-t0)/1000); toast.tick=null; toast((typeof text==="function"?text(s):text)+(s>=1?" · "+s+" s":""),{sticky:true,busy:true}); toast.tick=iv; };   /* toast() stops the running timer: hide ours from it while redrawing */
  show(); iv=setInterval(show,1000); toast.tick=iv; return function(){ clearInterval(iv); }; }
/* The first required field still empty in the open form, as [message, id of the box to focus]; null when all are filled. */
function missingField(){
  var k=launchForm.kind, r=launchForm.rc, t=launchForm.tl, v=function(id){ var e=$("#"+id); return e?e.value.trim():""; };
  if(k==="recipe"&&r.prepOnly){
    if(!(r.pname||"").trim()) return ["Give the prepared data a name.","f-rpname"];
    if(!r.kind) return ["Choose the kind of model.",""];
    if(!r.model) return ["Choose the model whose tokenizer to use.",r.modelOther?"f-rmodel":"f-rmodelsel"];
    if(!r.raw.train) return ["Give the training file.","f-rawtrain"];
    if(r.kind==="multimodal"&&!r.mods.length) return ["Choose what the data holds besides text: image, video or audio.",""];
    if(!r.raw.format) return ["Choose the format of your file.",""];
    return null;
  }
  if(k==="recipe"){
    if(!r.name) return ["Give the recipe a name.","f-rname"];
    if(r.method==="custom") return r.yaml.trim()||r.base?null:["Load a recipe or write its YAML.","f-ryaml"];
    if(!r.model) return ["Choose the base model.",r.modelOther?"f-rmodel":"f-rmodelsel"];
    if(r.kind==="multimodal"&&!r.mods.length) return ["Choose what the data holds besides text: image, video or audio.",""];
    if(!r.method) return ["Choose a method.",""];
    if(!(r.trainOther?r.trainPath:r.train)) return ["Choose the training data.",r.trainOther?"f-rtrain-path":"f-rtrain"];
    if((r.mix||[]).length){ var say=mixSay(r); if(!/^(Every row|The model learns)/.test(say)) return [say,(r.mix.map(function(m,i){return mixPath(m)?"":(m.other?"f-mixp":"f-mix")+i}).filter(Boolean)[0])||"f-mixw"]; }
    return null;
  }
  if(k==="train"||k==="sweep"){ if(!v("f-recipe")) return ["Choose a recipe.","f-recipe"];
    if(k==="sweep"){ if(!launchForm.sw.name.trim()) return ["Give the sweep a name.","f-swname"]; if(!launchForm.sw.rows.some(function(x){return x.k.trim()&&x.v.trim()})) return ["Add at least one option to try, with its values.",""]; }
    return null; }
  if(k==="register"){ if(!v("f-run")) return ["Choose a trained model.","f-runsel"]; if(!v("f-name")) return ["Give the registry name.","f-name"]; return null; }
  if(k==="resume") return launchForm.run?null:["Choose a stopped run.","f-runsel"];
  if(k==="eval"){ if(!launchForm.evalSel.length) return ["Choose a model to benchmark.","f-runadd"]; if(!tasksValue()) return ["Choose at least one test.",""]; return null; }
  if(k==="serve"){ if(!launchForm.pick) return ["Choose a model.","f-pick"]; if(launchForm.pick==="custom"&&!v("f-mpath")) return ["Give the model folder.","f-mpath"]; if(launchForm.shareOn&&!((launchForm.sv||{}).share||"").trim()) return ["Give the name people will use for this model.","f-share"]; if(launchForm.shareOn&&(launchForm.serveMore||[]).length) return ["Share one model at a time: each model needs its own name.","f-share"]; return null; }
  if(k==="tools"){
    if(t.tool==="recommend") return v("f-tmodel")?null:["Give a model.","f-tmodel"];
    if(t.tool==="export") return v("f-run")?null:["Choose a trained model.","f-runsel"];
    if(t.tool==="clean"||t.tool==="split"){ if(!v("f-tinput")&&!t.input) return ["Choose the data.","f-tinput"]; if(t.tool==="clean"&&!t.format) return ["Choose the layout of the data.",""]; return null; }
    if(!v("f-run")) return ["Choose a trained model.","f-runsel"];
    if(!t.mode) return ["Choose what to do.",""];
    if(t.mode!=="code"&&!v("f-tjudge")) return ["Choose a judge model.","f-tjudge"];
  }
  return null;
}
function blockMissing(){ var m=missingField(); if(!m) return false; showResult("bad","Not filled in yet",m[0]); var e=m[1]&&$("#"+m[1]); if(e&&!e.hidden) e.focus(); return true; }
function send(action){
  if(launchForm.busy) return;
  if(blockMissing()) return;
  if(launchForm.kind==="eval"&&launchForm.evalSel.length>1){ sendEvalMany(action); return; }
  if(launchForm.kind==="serve"&&((launchForm.serveMore||[]).length||serverCount()>1)){ sendServeMany(action); return; }
  var f=formData(action);
  if(action==="start"&&(launchForm.kind==="train"||launchForm.kind==="resume"||launchForm.kind==="sweep")&&!launchForm.confirm){
    launchForm.confirm=true; var g=launchForm.opts.gpus_per_node, n=parseInt(f.nodes,10)||0;
    $("#startgo").textContent=launchForm.kind==="sweep"?"Yes, queue "+sweepCount()+" jobs of "+n+(n===1?" node":" nodes"):"Yes, start on "+n+(n===1?" node":" nodes")+(g?" ("+n*g+" GPUs)":""); $("#startgo").classList.add("confirm");
    setTimeout(function(){ if(launchForm.confirm){ launchForm.confirm=false; $("#startgo").textContent="Start"; $("#startgo").classList.remove("confirm"); } },6000);
    return;
  }
  launchForm.confirm=false; $("#startgo").textContent=goLabel(launchForm.kind); $("#startgo").classList.remove("confirm");
  launchForm.busy=true; $("#startcheck").disabled=$("#startgo").disabled=true;
  var t0=Date.now(), what=action==="check"?(launchForm.kind==="recipe"?"Writing the recipe preview":"Checking: the recipe, the model's tokenizer, the data and the partition limits"):"Sending to Slurm";
  var tick=function(){ if(!launchForm.busy) return; var s=Math.round((Date.now()-t0)/1000); showResult("busy", what+" …"+(s>=1?" "+s+" s":""), ""); };
  tick(); var tickTimer=setInterval(tick,1000);
  api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(f)}).then(function(r){
    clearInterval(tickTimer);
    if(r.j.error){ showResult("bad","Not started",r.j.error); return; }
    if(r.j.pending){ followStart(r.j.pending, launchForm.kind==="train"?"Training":launchForm.kind==="serve"?"Endpoint":launchForm.kind==="resume"?"Resumed run":launchForm.kind==="tools"?({export:"Export",clean:"Cleaning",split:"Splitting",judge:"Judging"}[launchForm.tl.tool]||"Tool"):"Benchmark"); $("#startbox").close(); return; }
    if(r.j.dry&&launchForm.kind==="recipe"){ showResult("ok","This is the recipe that would be written. Nothing was saved yet.",r.j.output); return; }
    if(r.j.ok&&launchForm.kind==="recipe"){
      launchForm.recipe=r.j.recipe; (launchForm.flow=launchForm.flow||{}).recipe=r.j.recipe; toast("Saved the recipe "+r.j.recipe+". Next: choose how many nodes and press Start to train it.");
      startGo("train",true); launchForm.step=0; api("api/launch",{headers:{"X-Requested-With":"bhaskera"}}).then(function(o){ launchForm.opts=o.j; renderStart(); }); return;
    }
    if(launchForm.kind==="tools"&&launchForm.tl.tool==="recommend"){ showResult(r.j.ok?"ok":"bad", r.j.ok?"Recommended setup":"Could not recommend", r.j.output); return; }
    if(r.j.dry){ showResult(r.j.ok?"ok":"bad", r.j.ok?"Everything checks out. Nothing was submitted.":"A check failed. Nothing was submitted.", r.j.output, r.j.command); return; }
    if(launchForm.kind==="sweep"&&!r.j.dry){
      var js=r.j.jobs||[];
      if(r.j.ok&&r.j.output.indexOf("waiting for room")<0){ toast("Sweep queued: "+js.length+" jobs (#"+js.join(", #")+"). The runs appear under Training runs; compare them there.",{check:true}); $("#startbox").close(); refresh(); return; }
      showResult(r.j.ok?"ok":"bad", js.length?"Queued "+js.length+" of the trials":"Not submitted", r.j.output); refresh(); return;
    }
    if(r.j.ok&&launchForm.kind==="register"){
      toast(r.j.output.split("\n")[0]+". It is listed under Models."); $("#startbox").close(); loadModels(); return;
    }
    if(r.j.ok){
      var what=launchForm.kind==="train"?"Training":launchForm.kind==="serve"?"Endpoint":launchForm.kind==="resume"?"Resumed run":launchForm.kind==="tools"?({export:"Export",clean:"Cleaning",split:"Splitting",judge:"Judging"}[launchForm.tl.tool]||"Tool"):"Benchmark";
      toast(what+" submitted as job #"+r.j.job+(launchForm.kind==="serve"?startedSay():"."));
      $("#startbox").close(); refresh();
      setTimeout(function(){ var c=document.querySelector('[data-job-card="'+r.j.job+'"]'); if(c){ c.scrollIntoView({block:"center",behavior:"smooth"}); c.classList.add("flash"); } },1500);
    } else showResult("bad","Not submitted",r.j.output);
  }).catch(function(){ clearInterval(tickTimer); showResult("bad","Not started","The page could not reach the hub."); }).then(function(){ clearInterval(tickTimer); launchForm.busy=false; if(launchForm.opts) $("#startcheck").disabled=$("#startgo").disabled=!launchForm.opts.enabled; });
}
/* A start is answered at once; submit.sh finishes in the background and this follows it, so the page never waits on the login node. */
function followStart(token, what){
  var stop=busyToast(function(s){ return what+": "+(s<4?"checking the recipe and the limits":"handing the job to Slurm"); });
  var tries=0;
  var look=function(){
    api("api/launch?pending="+encodeURIComponent(token),{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){
      var j=r.j||{};
      if(!j.done){ if(++tries<400) setTimeout(look, tries<20?1000:3000); else { stop(); toast(what+": still not answered; look under Jobs in a minute.",{ms:10000}); } return; }
      stop();
      if(j.ok&&j.job){ toast(what+" submitted as job #"+j.job+(what==="Endpoint"?startedSay():"."),{ms:4000,check:true}); refresh();
        setTimeout(function(){ var c=document.querySelector('[data-job-card="'+j.job+'"]'); if(c){ c.scrollIntoView({block:"center",behavior:"smooth"}); c.classList.add("flash"); } },1500); }
      else { toast(what+" was not submitted: the reason is in the form.",{ms:8000}); openStart(launchForm.kind); setTimeout(function(){ showResult("bad",what+" was not submitted",j.output||"",j.command); },300); }
    }).catch(function(){ if(++tries<400) setTimeout(look,3000); else stop(); });
  };
  setTimeout(look, 600);
}
function addOwnTest(){
  var o=launchForm.own, f={kind:"evaltask",action:"start",name:o.name,data:o.data,question_field:o.q||"question",answer_field:o.a||"answer",test_kind:o.kind||"qa"};
  showResult("","Writing the test …","");
  api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(f)}).then(function(x){
    if(x.j.error){ showResult("bad","Not added",x.j.error); return; }
    if(!x.j.ok){ showResult("bad","Not added",x.j.output); return; }
    launchForm.tasks[o.name]=1; launchForm.own={name:"",data:"",q:"question",a:"answer"};
    api("api/launch",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){ launchForm.opts=r.j; renderStart(); toast("Added the test "+o.name+" and ticked it."); });
  }).catch(function(){ showResult("bad","Not added","The page could not reach the hub."); });
}
function sendServeMany(action){
  var first=formData(action), ids=[first.model?"m:"+first.model:first.run].concat(launchForm.serveMore||[]), jobs=[], notes=[], bad=false, same=serverCount();
  while(ids.length<same) ids.push(ids[0]);
  launchForm.busy=true; $("#startcheck").disabled=$("#startgo").disabled=true; showResult("",action==="check"?"Checking …":"Starting "+ids.length+" endpoints …","");
  var step=function(i){
    if(i>=ids.length) return Promise.resolve();
    var f=Object.assign({},first);
    if(i>0&&same<2){ delete f.run; delete f.model; delete f.checkpoint; if(ids[i].indexOf("m:")===0) f.model=ids[i].slice(2); else f.run=ids[i]; }
    return api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(f)}).then(function(r){
      var nm=same>1?"Server "+(i+1):pickName(ids[i]);
      if(r.j.error){ bad=true; notes.push(nm+": "+r.j.error); return; }
      if(r.j.ok&&!r.j.dry) jobs.push(r.j.job);
      if(!r.j.ok) bad=true;
      notes.push(nm+": "+(r.j.ok?(r.j.dry?"checks out":"job #"+r.j.job):"not started"));
      if(!r.j.ok&&r.j.output) notes.push("  "+r.j.output.split("\n").slice(-2).join(" "));
    }).then(function(){ return new Promise(function(res){ setTimeout(res,2200); }); }).then(function(){ return step(i+1); });
  };
  step(0).then(function(){
    if(action==="check") showResult(bad?"bad":"ok","Checked "+ids.length+(same>1?" servers":" models")+". Nothing was started.",notes.join("\n"));
    else if(jobs.length===ids.length){ launchForm.serveMore=[]; toast(same>1?jobs.length+" servers started under the name "+first.share+".":jobs.length+" endpoints started. When they are ready, ask one question and compare the answers here.",{check:true}); $("#startbox").close(); refresh(); }
    else showResult("bad",jobs.length+" of "+ids.length+" started",notes.join("\n"));
  }).catch(function(){ showResult("bad","Not started","The page could not reach the hub."); }).then(function(){ launchForm.busy=false; if(launchForm.opts) $("#startcheck").disabled=$("#startgo").disabled=!launchForm.opts.enabled; });
}
function sendEvalMany(action){
  var runs=launchForm.evalSel.slice(), base=formData(action), jobs=[], notes=[];
  launchForm.busy=true; $("#startcheck").disabled=$("#startgo").disabled=true; showResult("",action==="check"?"Checking …":"Submitting "+runs.length+" jobs …","");
  var step=function(i){
    if(i>=runs.length) return Promise.resolve();
    var f=Object.assign({},base); delete f.run; delete f.model;
    if(runs[i].indexOf("m:")===0){ f.model=runs[i].slice(2); delete f.skip_base; } else f.run=runs[i];
    return api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(f)}).then(function(r){
      var nm=pickName(runs[i]);
      if(r.j.error){ notes.push(nm+": "+r.j.error); return; }
      if(r.j.ok&&!r.j.dry) jobs.push(r.j.job);
      notes.push(nm+": "+(r.j.ok?(r.j.dry?"checks out":"job #"+r.j.job):"not submitted"));
      if(!r.j.ok&&r.j.output) notes.push("  "+r.j.output.split("\n").slice(-2).join(" "));
    }).then(function(){ return new Promise(function(res){ setTimeout(res,2200); }); }).then(function(){ return step(i+1); });
  };
  step(0).then(function(){
    if(action==="check") showResult(notes.some(function(n){return /not submitted|^[^:]+: [A-Z]/.test(n)&&!/checks out/.test(n)})?"bad":"ok","Checked "+runs.length+" models. Nothing was submitted.",notes.join("\n"));
    else if(jobs.length===runs.length){ toast(jobs.length+" benchmark jobs submitted. Compare them on this page when they finish.",{check:true}); $("#startbox").close(); refresh(); }
    else showResult("bad",jobs.length+" of "+runs.length+" submitted",notes.join("\n"));
  }).catch(function(){ showResult("bad","Not started","The page could not reach the hub."); }).then(function(){ launchForm.busy=false; if(launchForm.opts) $("#startcheck").disabled=$("#startgo").disabled=!launchForm.opts.enabled; });
}
function loadBase(){
  var base=val("f-rbase"); if(!base){ showResult("bad","Pick something to start from",""); return; }
  api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify({kind:"recipe",action:"show",base:base})}).then(function(x){
    if(x.j.error){ showResult("bad","Could not load it",x.j.error); return; }
    launchForm.rc.yaml=x.j.output; launchForm.rc.base=base; launchForm.rc.copy=true; $("#startout").hidden=true; renderStart();
  });
}
/* Prepare data writes recipes/tokenize-<name>.yaml and never over an existing one: say so beside the name, only when it is taken. */
function pnameTaken(n){ return !!n&&(((launchForm.opts||{}).recipes)||[]).some(function(x){ return x.file==="tokenize-"+n+".yaml"; }); }
function pnameWarn(n){ return pnameTaken(n)?n+" is already used. Pick another name.":""; }
function prepareData(){
  if(launchForm.prepBusy) return; if(blockMissing()) return; if(launchForm.rc.prepOnly&&pnameTaken(launchForm.rc.pname)){ var pi=$("#f-rpname"); if(pi) pi.focus(); return; } launchForm.prepBusy=true;
  var r=launchForm.rc, f={action:"start",kind:"tokenize",name:(r.prepOnly&&r.pname)||r.name,model:r.model,train_path:r.raw.train,val_path:r.raw.val,format:r.raw.format,seq_len:r.raw.seq,model_kind:r.kind};
  if(r.kind==="multimodal"){ f.modalities=r.mods; f.media_root=r.raw.media; }
  showResult("","Submitting the tokenising job …","");
  api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify(f)}).then(function(x){
    if(x.j.error){ showResult("bad","Not started",x.j.error); return; }
    if(x.j.ok){ (launchForm.flow=launchForm.flow||{}).data=x.j.job; refresh();
      $("#startout").hidden=true; doneTick($("#startgo"),"Tokenization job #"+x.j.job+" started");          /* a ticked circle on the button says it, no message */
      setTimeout(function(){ if(!$("#startbox").open) return;
        if(!launchForm.flowOn){ $("#startbox").close(); return; }
        launchForm.rc.prepOnly=false; launchForm.kind="recipe"; renderStart(); var bd=$("#startbox .dlgbody"); if(bd) bd.scrollTop=0; },1300); }
    else showResult("bad","Not submitted",x.j.output);
  }).catch(function(){ showResult("bad","Not started","The page could not reach the hub."); }).then(function(){ launchForm.prepBusy=false; });
}
/* Moving from one form to another inside the open dialog (New recipe -> Train, Train -> New recipe) keeps a trail, so Back
   returns to the form before with what was typed in it. */
/* Training is three forms in a row: prepare the data, write the recipe, start it. The bar on top shows where you are and
   moves between them both ways; every choice made on a step stays when you come back to it. */
function flowStep(){ var k=launchForm.kind; if(!launchForm.flowOn) return ""; return k==="train"?"train":k==="recipe"?(launchForm.rc.prepOnly?"data":"recipe"):""; }
function renderSteps(){
  var bar=$("#startsteps"), cur=flowStep(), r=launchForm.rc, fl=launchForm.flow||(launchForm.flow={});
  bar.hidden=!cur; if(!cur){ return; } $("#startback").hidden=true;
  var done={data:!!(fl.data||r.train||r.trainPath), recipe:!!(fl.recipe||(cur==="train"&&launchForm.recipe)), train:false};
  var say={data:fl.data?"Job #"+fl.data+" submitted":r.train?"Data chosen":"Skip if your data is ready",
           recipe:fl.recipe?fl.recipe:r.name?r.name:"Model, data and settings", train:launchForm.recipe&&cur==="train"?"Nodes and time":"Nodes and time"};
  var names={data:"Tokenize data",recipe:"Create recipe",train:"Train"};
  bar.innerHTML=["data","recipe","train"].map(function(st,i){
    var on=st===cur, ok=done[st]&&!on;
    var ic='<span class="sn" aria-hidden="true">'+(ok?'<svg viewBox="0 0 16 16"><path d="M3.8 8.4l2.8 2.8 5.6-6"/></svg>':(i+1))+'</span>';
    return '<li class="'+(on?"on":ok?"done":"")+'"><button type="button" data-step="'+st+'"'+(on?' aria-current="step"':'')+' aria-label="Step '+(i+1)+': '+names[st]+(ok?", done":"")+'">'+ic+'<span style="min-width:0"><span class="sl">'+names[st]+'</span><small>'+esc(say[st])+'</small></span></button></li>';
  }).join("");
}
$("#startsteps").addEventListener("click",function(e){ var b=e.target.closest("[data-step]"); if(!b) return; var st=b.getAttribute("data-step"); if(st===flowStep()) return;
  if(st==="train"){ launchForm.kind="train"; }
  else { launchForm.kind="recipe"; launchForm.rc.prepOnly=st==="data"; }
  launchForm.step=0; launchForm.trail=[]; renderStart(); var body=$("#startbox .dlgbody"); if(body) body.scrollTop=0; });
function startGo(kind,quiet){ if($("#startbox").open&&kind&&kind!==launchForm.kind){ (launchForm.trail=launchForm.trail||[]).push(launchForm.kind); }
  launchForm.kind=kind; $("#startback").hidden=!(launchForm.trail&&launchForm.trail.length); }
$("#startfields").addEventListener("change",function(e){ if(e.target.id!=="f-ttogg") return;   /* Split data: the test part is a switch */
  var tt=launchForm.tl; ["val","seed","name"].forEach(function(k){ var x=$("#f-t"+k); if(x) tt[k]=x.value; });
  if(e.target.checked) tt.test=tt.testWas||2; else { tt.testWas=val("f-ttest")||2; tt.test=0; } renderStart(); var sw=$("#f-ttogg"); if(sw) sw.focus(); });
$("#startback").addEventListener("click",function(){ var t=launchForm.trail||[]; if(!t.length) return; launchForm.kind=t.pop(); launchForm.step=0; this.hidden=!t.length; renderStart(); });
$("#startbox").addEventListener("close",function(){ launchForm.trail=[]; launchForm.flow={}; $("#startback").hidden=true; });
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#f-newrecipe"); if(!b) return; startGo("recipe"); launchForm.step=0; renderStart(); });
function openStart(kind,run){
  if(!$("#startbox").open){ launchForm.part=""; launchForm.nodelist=""; NP.open=false; launchForm.trail=[]; launchForm.shareOn=false; if(launchForm.sv){ launchForm.sv.share=""; launchForm.sv.servers="1"; }   /* sharing is chosen each time */
    launchForm.flowOn=!((kind||launchForm.kind)==="recipe"&&launchForm.rc.prepOnly); }   /* Tokenize data opened from Datasets stands alone: no step bar */
  startGo(kind||launchForm.kind); if(run){ launchForm.run=run; launchForm.pick=run; launchForm.evalSel=[run]; }
  var cached=launchForm.opts||pathOpts;
  if(cached){ launchForm.opts=cached; renderStart(); if(!$("#startbox").open) $("#startbox").showModal(); }      /* open at once with what the page has */
  api("api/launch",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){ launchForm.opts=r.j; pathOpts=r.j; }).catch(function(){ if(!cached) launchForm.opts={enabled:false,reason:"The page could not reach the hub.",recipes:[],runs:[],partitions:[]}; }).then(function(){
    var typing=document.activeElement&&$("#startbox").contains(document.activeElement)&&/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName);
    if(!cached||(!typing&&!launchForm.busy)) renderStart();
    if(!$("#startbox").open) $("#startbox").showModal();
  });
}
$("#startclose").addEventListener("click", function(){ $("#startbox").close(); });
$("#startkind").addEventListener("click", function(e){ var b=e.target.closest(".choice"); if(b){ launchForm.kind=b.getAttribute("data-k"); launchForm.hours=""; launchForm.part=""; launchForm.nodelist=""; renderStart(); } });
$("#startfields").addEventListener("click", function(e){
  var b=e.target.closest("button"); if(!b) return;
  if(b.hasAttribute("data-n")){ launchForm.nodes=parseInt(b.getAttribute("data-n"),10); renderStart(); }
  else if(b.hasAttribute("data-who")){ launchForm.shareOn=b.getAttribute("data-who")==="key"; renderStart(); var sn=$("#f-share"); if(sn) sn.focus(); }
  else if(b.hasAttribute("data-h")){ launchForm.hours=b.getAttribute("data-h"); renderStart(); }
  else if(b.hasAttribute("data-smore")){ var si=(launchForm.serveMore||[]).indexOf(b.getAttribute("data-smore")); if(si>=0) launchForm.serveMore.splice(si,1); renderStart(); }
  else if(b.hasAttribute("data-alltests")){ launchForm.allTests=b.getAttribute("data-alltests")==="1"; renderStart(); }
  else if(b.hasAttribute("data-t")){ var t=b.getAttribute("data-t"); launchForm.tasks[t]=!launchForm.tasks[t]; renderStart(); }
  else if(b.hasAttribute("data-q")){ launchForm.quick=b.getAttribute("data-q")==="1"; launchForm.limitOwn=""; renderStart(); }
  else if(b.hasAttribute("data-ownk")){ launchForm.own.kind=b.getAttribute("data-ownk"); renderStart(); }
  else if(b.hasAttribute("data-owntest")){ launchForm.own.data=b.getAttribute("data-owntest"); if(!launchForm.own.name) launchForm.own.name=b.getAttribute("data-ownname"); renderStart(); }
  else if(b.hasAttribute("data-method")){ launchForm.rc.method=b.getAttribute("data-method"); if(launchForm.rc.tuning==="full"&&(launchForm.rc.method==="qlora"||launchForm.rc.method==="pipeline")){ launchForm.rc.tuning="lora"; setTuningLr("lora"); } renderStart(); }
  else if(b.hasAttribute("data-tuning")){
    var tn=b.getAttribute("data-tuning"); launchForm.rc.tuning=tn; setTuningLr(tn);
    if(tn==="full"){ launchForm.rc.ckpt="on"; if(launchForm.rc.method==="qlora"||launchForm.rc.method==="pipeline") launchForm.rc.method=launchForm.rc.kind==="multimodal"?"fsdp":"fsdp"; }
    renderStart();
  }
  else if(b.hasAttribute("data-reco")){
    var rm=(launchForm.rc.model||"").trim();
    if(!rm){ launchForm.rc.reco={err:"Pick or type a base model first."}; renderStart(); return; }
    launchForm.rc.reco={busy:true}; renderStart();
    postLaunch({kind:"tool",tool:"recommend",model:rm,json:true,full:launchForm.rc.tuning==="full",gpu:launchForm.gpu||(launchForm.opts||{}).default_gpu||""}).then(function(x){
      var d=x.j&&x.j.data; if(!d){ launchForm.rc.reco={err:(x.j&&(x.j.error||x.j.output))||"Could not work out a setup for that model."}; renderStart(); return; }
      var meth=d.quantization==="qlora"?"qlora":(d.strategy==="fsdp"&&d.hsdp_shard_size?"hsdp":d.strategy), avail=Object.keys((launchForm.opts&&launchForm.opts.methods)||{}).filter(function(m){return methodOk(launchForm.opts,m,launchForm.rc.kind)});
      if(avail.indexOf(meth)<0&&meth==="hsdp") meth="fsdp"; if(avail.indexOf(meth)>=0) launchForm.rc.method=meth; if(meth==="hsdp") launchForm.rc.hsdp=String(d.hsdp_shard_size);
      launchForm.rc.tuning=d.method==="full"?"full":"lora"; if(launchForm.rc.tuning==="full") launchForm.rc.ckpt="on";
      launchForm.rc.reco={data:d,say:({qlora:"QLoRA",ddp:"DDP",fsdp:"FSDP2",hsdp:"HSDP",pipeline:"Pipeline"}[meth]||meth)+", "+(d.method==="full"?"full fine-tune":"LoRA")};
      renderStart();
    }).catch(function(){ launchForm.rc.reco={err:"The page could not reach the hub."}; renderStart(); });
  }
  else if(b.hasAttribute("data-dmode")){ launchForm.rc.dataMode=b.getAttribute("data-dmode"); renderStart(); }
  else if(b.hasAttribute("data-kind")){ launchForm.rc.kind=b.getAttribute("data-kind"); renderStart(); }
  else if(b.hasAttribute("data-mod")){ var mm=b.getAttribute("data-mod"), ix=launchForm.rc.mods.indexOf(mm); if(ix>=0) launchForm.rc.mods.splice(ix,1); else launchForm.rc.mods.push(mm); renderStart(); }
  else if(b.id==="f-rload"){ loadBase(); }
  else if(b.id==="f-advuse"){ var ad=(launchForm.advice||{}).data; if(ad&&ad.use){ launchForm.svOwn=false; useAdvice(ad.use); renderStart(); } }
  else if(b.hasAttribute("data-steps")){ launchForm.rc.steps=b.getAttribute("data-steps"); renderStart(); }
  else if(b.hasAttribute("data-lr")){ launchForm.rc.lr=b.getAttribute("data-lr"); renderStart(); }
  else if(b.hasAttribute("data-rank")){ launchForm.rc.rank=b.getAttribute("data-rank"); renderStart(); }
  else if(b.hasAttribute("data-ckpt")){ launchForm.rc.ckpt=b.getAttribute("data-ckpt"); renderStart(); }
  else if(b.hasAttribute("data-rawpick")){ var rp=b.getAttribute("data-rawpick"), rl=b.getAttribute("data-rawlay"); launchForm.rc.raw.train=rp; launchForm.rc.raw.pick=b.getAttribute("data-rawkey")||"custom"; launchForm.rc.raw.val=b.getAttribute("data-rawval")||"";   /* never keep the last dataset's validation file */
    if(rl==="image_folder"){ launchForm.rc.kind="multimodal"; launchForm.rc.raw.format="caption"; if(launchForm.rc.mods.indexOf("image")<0) launchForm.rc.mods=["image"]; }
    if(rl&&["chatml","alpaca","sharegpt","prompt_completion","dolly","qa","scored_response","tool_calling","reasoning"].indexOf(rl)>=0) launchForm.rc.raw.format=rl; renderStart(); if(!rp&&$("#f-rawtrain")) $("#f-rawtrain").focus(); }
  else if(b.hasAttribute("data-fmt")){ launchForm.rc.raw.format=b.getAttribute("data-fmt"); renderStart(); }
  else if(b.id==="f-rawgo"){ prepareData(); }
  else if(b.hasAttribute("data-mixadd")){ var mr=launchForm.rc; mr.mix=(mr.mix||[]).concat([{path:"",other:false,typed:"",weight:""}]); renderStart(); }
  else if(b.hasAttribute("data-mixdel")){ var md=launchForm.rc; md.mix.splice(+b.getAttribute("data-mixdel"),1); if(!md.mix.length) md.trainWeight=""; renderStart(); }
  else if(b.hasAttribute("data-prepnew")){ launchForm.rc.prepOnly=true; renderStart(); }
  else if(b.hasAttribute("data-name")){ launchForm.regname=b.getAttribute("data-name"); launchForm.regnameFor=launchForm.run; renderStart(); }
  else if(b.hasAttribute("data-step")){ launchForm.step=parseInt(b.getAttribute("data-step"),10); showResume(); }
  else if(b.hasAttribute("data-tool")){ launchForm.tl.tool=b.getAttribute("data-tool"); renderStart(); }
  else if(b.hasAttribute("data-tmode")){ launchForm.tl.mode=b.getAttribute("data-tmode"); renderStart(); }
  else if(b.hasAttribute("data-tfmt")){ if($("#f-tinput")) launchForm.tl.input=$("#f-tinput").value.trim(); launchForm.tl.format=b.getAttribute("data-tfmt"); renderStart(); }
  else if(b.hasAttribute("data-tpick")){ var tp=b.getAttribute("data-tpick"); launchForm.tl.input=tp; launchForm.tl.pick=b.getAttribute("data-tkey")||"custom"; if(b.getAttribute("data-tlay")) launchForm.tl.format=b.getAttribute("data-tlay"); renderStart(); if(!tp&&$("#f-tinput")) $("#f-tinput").focus(); }
  else if(b.hasAttribute("data-swmode")){ launchForm.sw.mode=b.getAttribute("data-swmode"); renderStart(); }
  else if(b.id==="f-swadd"){ launchForm.sw.rows.push({k:"",v:""}); renderStart(); }
  else if(b.hasAttribute("data-swdel")){ launchForm.sw.rows.splice(parseInt(b.getAttribute("data-swdel"),10),1); if(!launchForm.sw.rows.length) launchForm.sw.rows.push({k:"",v:""}); renderStart(); }
  else if(b.hasAttribute("data-run")){
    var rid=b.getAttribute("data-run");
    if(launchForm.kind==="eval"){ var at=launchForm.evalSel.indexOf(rid); if(at>=0){ if(launchForm.evalSel.length>1) launchForm.evalSel.splice(at,1); } else launchForm.evalSel.push(rid); var lastRun=launchForm.evalSel.filter(function(x){return x.indexOf("m:")<0}).pop(); if(lastRun) launchForm.run=lastRun; }
    else launchForm.run=rid;
    renderStart();
  }
  else if(b.id==="f-tgo"){ addOwnTest(); }
  else if(b.id==="f-maddgo"){ var mp=val("f-mpath"); if(mp){ var id="m:"+mp; if(launchForm.evalSel.indexOf(id)<0) launchForm.evalSel.push(id); launchForm.mpath=""; launchForm.addCustom=false; renderStart(); } }
});
$("#startfields").addEventListener("change", function(e){
  if(e.target.id==="f-runsel"){ launchForm.run=e.target.value; renderStart(); }
  else if(e.target.id==="f-ckpt"){ launchForm.ckpt=e.target.value; }
  else if(e.target.id==="f-runadd"&&e.target.value){ var v=e.target.value; if(v==="custom") launchForm.addCustom=true; else if(launchForm.evalSel.indexOf(v)<0) launchForm.evalSel.push(v); renderStart(); }
  else if(e.target.classList.contains("svin")){ svRead(e.target); if(e.target.id==="f-gpus"&&launchForm.sv.tp&&launchForm.sv.gpus%launchForm.sv.tp) launchForm.sv.tp=""; if(/^f-(engine|gpus|tp|snodes|4bit)$/.test(e.target.id)) launchForm.svOwn=true; if(/^f-(engine|gpus|tp|snodes|servers|4bit|sctx|trust)$/.test(e.target.id)){ var fid=e.target.id; renderStart(); var fe=$("#"+fid); if(fe) fe.focus(); } }
  else if(e.target.id==="f-pick"){ launchForm.pick=e.target.value; launchForm.ckpt=""; renderStart(); }
  else if(e.target.id==="f-smoreadd"&&e.target.value){ var sm=launchForm.serveMore=launchForm.serveMore||[]; if(sm.indexOf(e.target.value)<0&&sm.length<7) sm.push(e.target.value); renderStart(); }
  else if(e.target.id==="f-mpath"){ launchForm.mpath=e.target.value.trim(); if(launchForm.kind==="serve") renderStart(); }
});
$("#startfields").addEventListener("input", function(e){
  if(e.target.id==="f-mpath") launchForm.mpath=e.target.value.trim();
  if(e.target.classList.contains("svin")&&e.target.type==="number"){ svRead(e.target); if(e.target.id==="f-snodes"){ showSum(); drawNodePane(); } }
  if(e.target.id==="f-limit"){ var lv=parseInt(e.target.value,10); launchForm.limitOwn=lv>0?Math.min(lv,100000):""; [].forEach.call(document.querySelectorAll("#startfields [data-q]"),function(c){ c.setAttribute("aria-pressed",String(!launchForm.limitOwn&&(c.getAttribute("data-q")==="1")===launchForm.quick)); }); }
  if(e.target.id==="f-nodes"){ var n=parseInt(e.target.value,10); launchForm.nodes=n||launchForm.nodes; showSum(); drawNodePane(); }
  else if(e.target.id==="f-hours"){ launchForm.hours=e.target.value.trim(); showSum(); }
  if(launchForm.kind==="resume") showSum();
  else if(e.target.id==="f-recipe"){ launchForm.recipe=e.target.value; var rg=((launchForm.opts||{}).recipes||[]).filter(function(x){return x.file===launchForm.recipe})[0];
    if(rg&&rg.gpu&&rg.gpu!==(launchForm.gpu||(launchForm.opts||{}).default_gpu)&&((launchForm.opts||{}).gpu_types||[]).some(function(t){return t.name===rg.gpu})){ launchForm.gpu=rg.gpu; launchForm.part=""; launchForm.nodelist=""; renderStart(); }
    else fillInfo(); }
  else if(e.target.id==="f-note"){ launchForm.note=e.target.value; }
  else if(e.target.id==="f-alias"){ launchForm.alias=e.target.value.trim(); showSum(); }
  else if(e.target.id==="f-name"){ launchForm.regname=e.target.value.trim(); launchForm.regnameFor=launchForm.run; }
  else if(e.target.id==="f-swname"){ launchForm.sw.name=e.target.value.trim(); showSum(); }
  else if(e.target.id==="f-swtrials"){ launchForm.sw.trials=e.target.value.trim(); showSum(); }
  else if(e.target.hasAttribute("data-swk")){ launchForm.sw.rows[parseInt(e.target.getAttribute("data-swk"),10)].k=e.target.value; showSum(); }
  else if(e.target.hasAttribute("data-swv")){ launchForm.sw.rows[parseInt(e.target.getAttribute("data-swv"),10)].v=e.target.value; showSum(); }
  else if(e.target.id==="f-rname"){ launchForm.rc.name=e.target.value.trim(); }
  else if(e.target.id==="f-rsave"){ launchForm.rc.save=e.target.value.trim(); }
  else if(e.target.id==="f-rpname"){ launchForm.rc.pname=e.target.value.trim(); var pw=$("#f-rpwarn"); if(pw){ pw.hidden=!pnameTaken(launchForm.rc.pname); pw.textContent=pnameWarn(launchForm.rc.pname); } }
  else if(e.target.id==="f-rmodel"){ launchForm.rc.model=e.target.value.trim(); }
  else if(e.target.id==="f-rmodelsel"){
    var mv=e.target.value, mm=(launchForm.opts.model_catalog||[]).filter(function(x){return x.path===mv})[0];
    if(mv==="__other"){ launchForm.rc.modelOther=true; launchForm.rc.model=""; } else { launchForm.rc.modelOther=false; launchForm.rc.model=mv; if(mm) launchForm.rc.kind=mm.kind; }
    renderStart();
  }
  else if(e.target.id==="f-rtrain"){ if(e.target.value==="__other"){ launchForm.rc.trainOther=true; } else { launchForm.rc.trainOther=false; launchForm.rc.train=e.target.value; launchForm.rc.trainPicked=true; } renderStart(); }
  else if(e.target.id==="f-rval"){ launchForm.rcValTouched=true; if(e.target.value==="__other"){ launchForm.rc.valOther=true; } else { launchForm.rc.valOther=false; launchForm.rc.val=e.target.value; } renderStart(); }
  else if(e.target.id==="f-rtrain-path"){ launchForm.rc.trainPath=e.target.value.trim(); }
  else if(/^f-mix[wp]\d*$/.test(e.target.id)){
    var mi=e.target.id.slice(6), mt=e.target.value.trim(), mf=launchForm.rc;
    if(mi==="") mf.trainWeight=mt; else if(e.target.id.charAt(5)==="w") mf.mix[+mi].weight=mt; else mf.mix[+mi].typed=mt;
    var ms=$("#f-mixsay"); if(ms) ms.textContent=mixSay(mf);
  }
  else if(e.target.hasAttribute&&e.target.hasAttribute("data-mixsel")){ var mx=launchForm.rc.mix[+e.target.getAttribute("data-mixsel")]; if(e.target.value==="__other") mx.other=true; else { mx.other=false; mx.path=e.target.value; } renderStart(); }
  else if(e.target.id==="f-rval-path"){ launchForm.rc.valPath=e.target.value.trim(); }
  else if(e.target.id==="f-rsteps"){ if(e.target.value.trim()) launchForm.rc.steps=e.target.value.trim(); }
  else if(e.target.id==="f-rlr"){ if(e.target.value.trim()) launchForm.rc.lr=e.target.value.trim(); }
  else if(e.target.id==="f-rrank"){ if(e.target.value.trim()) launchForm.rc.rank=e.target.value.trim(); }
  else if(e.target.id==="f-rbatch"){ launchForm.rc.batch=e.target.value.trim(); }
  else if(e.target.id==="f-rkeep"){ launchForm.rc.keep=e.target.value.trim(); }
  else if(e.target.id==="f-rckdir"){ launchForm.rc.ckdir=e.target.value; }
  else if(e.target.id==="f-raccum"){ launchForm.rc.accum=e.target.value.trim(); }
  else if(e.target.id==="f-revery"){ launchForm.rc.every=e.target.value.trim(); }
  else if(e.target.id==="f-revals"){ launchForm.rc.evals=e.target.value.trim(); }
  else if(e.target.id==="f-rawtrain"){ launchForm.rc.raw.train=e.target.value.trim(); }
  else if(e.target.id==="f-rawval"){ launchForm.rc.raw.val=e.target.value.trim(); }
  else if(e.target.id==="f-rawseq"){ launchForm.rc.raw.seq=e.target.value.trim(); }
  else if(e.target.id==="f-tname"){ launchForm.own.name=e.target.value.trim(); }
  else if(e.target.id==="f-tdata"){ launchForm.own.data=e.target.value.trim(); }
  else if(e.target.id==="f-tname"&&launchForm.own){ launchForm.own.name=e.target.value.trim(); }
  else if(e.target.id==="f-tq"){ launchForm.own.q=e.target.value.trim(); }
  else if(e.target.id==="f-ta"){ launchForm.own.a=e.target.value.trim(); }
  else if(e.target.id==="f-skipbase"){ launchForm.skipBase=e.target.checked; }
  else if(e.target.id==="f-shots"){ launchForm.shots=e.target.value.trim(); }
  else if(e.target.id==="f-gpu"){ launchForm.gpu=e.target.value; if(launchForm.rc&&launchForm.rc.reco) launchForm.rc.reco=null; launchForm.part=""; launchForm.nodelist=""; renderStart(); }
  else if(e.target.id==="f-part"){ launchForm.part=e.target.value; showSum(); drawNodePane(); }
  else if(e.target.id==="f-nodelist"){ launchForm.nodelist=e.target.value; drawNodePane(); }
  else if(/^f-ev(bs|dt|gp|td|nd)$/.test(e.target.id)){ launchForm.evx=launchForm.evx||{}; launchForm.evx[e.target.id.slice(4)]=e.target.value.trim(); if(e.target.id==="f-evnd"){ showSum(); drawNodePane(); } }
  else if(e.target.id==="f-rawmedia"){ launchForm.rc.raw.media=e.target.value.trim(); }
  else if(e.target.id==="f-rhsdp"){ launchForm.rc.hsdp=e.target.value.trim(); }
  else if(e.target.id==="f-rep"){ launchForm.rc.ep=e.target.value.trim(); }
  else if(e.target.id==="f-rcp"){ launchForm.rc.cp=e.target.value.trim(); }
  else if(e.target.id==="f-rstages"){ launchForm.rc.stages=e.target.value.trim(); }
  else if(e.target.id==="f-rmicro"){ launchForm.rc.micro=e.target.value.trim(); }
  else if(e.target.id==="f-ryaml"){ launchForm.rc.yaml=e.target.value; launchForm.rc.copy=launchForm.rc.copy&&!!launchForm.rc.base; }
  else if(e.target.id==="f-rbase"){ launchForm.rc.base=e.target.value; }
  else if(e.target.id==="f-rfind"){ filterSettings(e.target.value); }
  else if(e.target.hasAttribute("data-set")){ setSetting(e.target); }
});
function setSetting(el){
  var k=el.getAttribute("data-set"), v=el.value.trim(); if(v==="") delete launchForm.rc.settings[k]; else launchForm.rc.settings[k]=v;
  var n=Object.keys(launchForm.rc.settings).length, c=$("#f-setcount"); if(c) c.textContent=n?n+" changed":"";
}
function filterSettings(q){
  q=q.trim().toLowerCase(); var groups=document.querySelectorAll("#f-setlist .setgroup");
  Array.prototype.forEach.call(groups,function(g){ var any=false;
    Array.prototype.forEach.call(g.querySelectorAll(".setrow"),function(r){ var on=!q||r.getAttribute("data-find").indexOf(q)>=0; r.hidden=!on; if(on) any=true; });
    g.hidden=!any; });
}
$("#startfields").addEventListener("toggle", function(e){
  if(e.target.id==="sv-adv"){ launchForm.svOpen=e.target.open; return; }
  var k=e.target.getAttribute&&e.target.getAttribute("data-od"); if(!k||launchForm.kind!=="recipe") return;
  var was=!!launchForm.rc.open[k]; launchForm.rc.open[k]=e.target.open; if(k==="all"&&e.target.open&&!was) renderStart();
}, true);
$("#startcheck").addEventListener("click", function(){ send("check"); });
$("#startgo").addEventListener("click", function(){ if(launchForm.kind==="recipe"&&launchForm.rc.prepOnly){ prepareData(); return; } send("start"); });

/* ---- Jobs page (console design): table of running, queued and ended jobs, a details panel, the node map ---- */
var JS={tab:"all",q:"",kinds:[],sort:{k:"id",dir:-1},sel:null,checked:{},page:0,ptab:"Summary",gpus:null,logFor:null,logLines:null,logTimer:null,batchArmed:0,dismissed:null};

var JKIND={train:"Fine-tuning",tokenize:"Data preparation",eval:"Benchmark",judge:"Judging",serve:"Endpoint",tool:"Tool",other:"Other job"};
var JSTATE={serving:{t:"Serving",o:0},running:{t:"Running",o:1},queued:{t:"Queued",o:2},failed:{t:"Failed",o:3},completed:{t:"Completed",o:4},cancelled:{t:"Cancelled",o:5}};
var FAIL_LABEL={TIMEOUT:"Time limit reached",NODE_FAIL:"A node failed",OUT_OF_MEMORY:"Out of memory",BOOT_FAIL:"A node did not start",PREEMPTED:"Preempted",DEADLINE:"Deadline passed"};
var WAIT_REASON={Resources:"the nodes it needs are busy",Priority:"other jobs are ahead of it",Dependency:"it waits for another job",QOSMaxJobsPerUserLimit:"you already run as many jobs as this partition allows",
  AssocGrpGRES:"your account's GPU limit is reached",ReqNodeNotAvail:"some nodes it asked for are not available",PartitionNodeLimit:"it asks for more nodes than the partition allows",BeginTime:"it starts at a set time"};
try{ JS.dismissed=sessionStorage.getItem("exaai-note-dismissed"); }catch(e){}
function ic(n,cls){ return '<svg class="ic'+(cls?" "+cls:"")+'" aria-hidden="true"><use href="#i-'+n+'"/></svg>'; }
/* A running job's time, counting on between refreshes: the seconds Slurm gave when the page last heard from the hub, plus the time since. */
function liveHms(sec,lim){ return '<span data-el="'+(sec||0)+'" data-at="'+(lastOk||Date.now())+'"'+(lim?' data-lim="'+lim+'"':'')+'>'+hms(sec)+'</span>'; }
function tickTimes(){ var now=Date.now(); document.querySelectorAll("[data-el]").forEach(function(e){ var s=Number(e.getAttribute("data-el"))+(now-Number(e.getAttribute("data-at")))/1000, l=Number(e.getAttribute("data-lim"))||0; if(l) s=Math.min(s,l); e.textContent=hms(s);
  var bar=e.closest(".blk")&&e.closest(".blk").querySelector(".pbar[data-live] i"); if(bar&&l) bar.style.width=(100*s/l).toFixed(1)+"%"; }); }
function hms(s){ if(s==null) return "–"; s=Math.max(0,Math.round(s)); var h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60; return h+":"+String(m).padStart(2,"0")+":"+String(x).padStart(2,"0"); }
function waitText(r){ return WAIT_REASON[r]||String(r||"").replace(/([a-z])([A-Z])/g,"$1 $2").toLowerCase(); }
function jstate(j,ended){
  if(!ended) return j.state==="PENDING"?"queued":(j.kind==="serve"?"serving":"running");
  if(j.state==="TIMEOUT"&&j.kind==="serve") return "completed";       /* an endpoint always ends at its time limit: that is its normal end */
  return j.state==="COMPLETED"?"completed":j.state==="CANCELLED"?"cancelled":"failed";
}
function plainWhy(x){                                                  /* Slurm's "*** JOB n ON node CANCELLED AT t DUE TO ... ***" as a sentence */
  x=String(x||""); var m=x.match(/\*\*\*\s*JOB\s+\d+\s+ON\s+(\S+)\s+CANCELLED AT\s+(\S+)\s+DUE TO\s+([A-Z ]+?)\s*\*\*\*/);
  if(m){ var t=Date.parse(m[2]), w=isNaN(t)?m[2]:when(t);
    return {"TIME LIMIT":"Slurm stopped it on "+m[1]+" at "+w+" because it reached its time limit.","NODE FAILURE":"Slurm stopped it at "+w+" because node "+m[1]+" failed.",
            "PREEMPTION":"Slurm stopped it at "+w+" to make room for a higher-priority job."}[m[3]]||("Slurm stopped it on "+m[1]+" at "+w+" ("+m[3].toLowerCase()+")."); }
  return x.replace(/\bPROBLEM:\s*/g,"").replace(/^\[[^\]]*\]\s*/,"").replace(/^(slurmstepd:\s*)?error:\s*/i,"").replace(/\*\*\*/g,"").trim();
}
function runOf(id){ return ((state&&state.runs)||[]).filter(function(r){ return String(r.job)===String(id); })[0]||null; }
function jrows(){
  var s=state||{}, out=[], seen={};
  (s.jobs||[]).forEach(function(j){ seen[j.id]=1;
    out.push({id:Number(j.id),name:jobLabel(j),kind:JKIND[j.kind]||JKIND.other,k:j.kind||"other",st:jstate(j,false),secs:j.state==="PENDING"?null:(j.elapsed_s||0),
              nodes:j.node_count||0,part:j.partition||"",run:j.run||runOf(j.id),j:j,ended:false}); });
  (s.ended||[]).forEach(function(j){ if(seen[j.id]) return;
    out.push({id:Number(j.id),name:jobLabel(j),kind:JKIND[j.kind]||JKIND.other,k:j.kind||"other",st:jstate(j,true),secs:j.elapsed_s>0?j.elapsed_s:null,end:j.end&&!isNaN(Date.parse(j.end))?Date.parse(j.end):null,
              nodes:j.node_count||0,part:j.partition||"",run:runOf(j.id),j:j,ended:true}); });
  /* A failure is resolved when a later job of the same name and kind finished, or is running or waiting
     (a restart, or the user starting it again). It stays in the list, but no longer raises the alarm. */
  out.forEach(function(r){ if(r.st!=="failed") return;
    var by=out.filter(function(o){ return o.id>r.id&&o.k===r.k&&o.name===r.name&&/completed|running|queued|serving/.test(o.st); }).sort(function(a,b){ return a.id-b.id; })[0];
    if(by) r.fixed=by; });
  return out;
}
function jrow(id){ return jrows().filter(function(r){ return r.id===id; })[0]||null; }
function jsub(r){
  var j=r.j, bits=[];
  if(r.fixed) bits.push("run again as #"+r.fixed.id+(r.fixed.st==="completed"?", completed":", "+r.fixed.st));
  if(r.run&&r.run.name&&r.run.name!==r.name) bits.push(r.run.name);
  if(j.serve&&j.serve.model) bits.push(String(j.serve.model).split("/").filter(Boolean).pop()+(j.serve.adapter?" + "+j.serve.adapter:""));
  if(r.part) bits.push(r.part);
  if(r.nodes) bits.push(r.nodes+(r.nodes===1?" node":" nodes")+(GPN?" × "+GPN+" GPUs":""));
  if(r.ended&&r.end) bits.push("ended "+when(r.end));
  return bits.join(" · ");
}
function jprog(r){
  var t=r.j.train||{};
  if(t.max_steps&&t.step!=null) return {p:Math.min(1,t.step/t.max_steps),t:Number(t.step).toLocaleString("en-US")+" of "+Number(t.max_steps).toLocaleString("en-US")+" steps"};
  if(t.progress!=null) return {p:t.progress,t:Math.round(100*t.progress)+"% done"};
  if(r.st==="completed") return {p:1,t:r.j.state==="TIMEOUT"?"Ended at its time limit":"Done"};
  return null;
}
/* Which stage a training job is in: 0 queued, 1 setting up, 2 training, 3 finishing, 4 done. null for other jobs and for
   jobs that ended without completing (their reason says more). The server reads the stage from the job log. */
var JSTEPS=["Queued","Setting up","Training","Finishing"];
function jstage(r){
  if(r.k!=="train") return null;
  var t=r.j.train||{}, p=jprog(r);
  if(r.st==="queued") return {i:0,label:jstatus(r)};
  if(r.st==="completed") return {i:4,label:"Done"};
  if(r.st!=="running") return null;
  var st=t.stage_stage||(t.step!=null?"training":"setup");
  if(st==="finishing") return {i:3,label:"Finishing: saving and closing"};
  if(st==="training") return {i:2,label:t.stage_label&&t.stage_label!=="training"?"Training: "+t.stage_label:(p?p.t:"Training"),p:p};
  return {i:1,label:"Setting up: "+(t.stage_label||"starting")};
}
function jstepsMini(g){ return '<span class="jsm" role="img" aria-label="Stage '+Math.min(4,g.i+1)+' of 4: '+esc(JSTEPS[Math.min(3,g.i)])+'">'+JSTEPS.map(function(n,k){ return '<i class="'+(k<g.i?"d":k===g.i?"c":"")+'" title="'+esc(n)+'"></i>'; }).join("")+'</span>'; }
function jstepsBig(g){ return '<ol class="jsb">'+JSTEPS.map(function(n,k){ return '<li class="'+(k<g.i?"d":k===g.i?"c":"")+'"><i></i><span>'+esc(n)+'</span></li>'; }).join("")+'</ol>'+(g.i<4?'<p class="jsbl">'+esc(g.label)+'</p>':''); }
function jstatus(r){
  var j=r.j;
  if(r.st==="queued") return "Waiting: "+(j.reason?waitText(j.reason):"for nodes");
  if(r.st==="serving") return j.serve&&j.serve.ready?"Ready"+(j.serve.metrics&&j.serve.metrics.requests!=null?" · "+j.serve.metrics.requests+" requests":""):"Loading the model";
  if(r.st==="failed") return FAIL_LABEL[j.state]||("Stopped with exit code "+(String(j.exit_code||"?").split(":")[0]));
  if(r.st==="cancelled") return "Cancelled";
  if((r.st==="running"||r.st==="serving")&&jstopping(j)) return "Stopping …";
  if(r.st==="running") return j.limit_s?dur(j.elapsed_s)+" of "+dur(j.limit_s)+" time limit":"Running";
  return "";
}
function stIcon(s){
  if(s==="running") return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="var(--okc)"/><path d="M5.3 8.2l1.8 1.8 3.6-3.8" fill="none" stroke="#fff" stroke-width="1.5"/></svg>';
  if(s==="serving") return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="var(--ac)"/><path d="M6.5 5.3v5.4L11 8z" fill="#fff"/></svg>';
  if(s==="queued") return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" fill="none" stroke="var(--tx3)" stroke-width="1.5" stroke-dasharray="2.4 1.8"/></svg>';
  if(s==="failed") return '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l6.6 12H1.4z" fill="var(--badc)"/><path d="M8 6v3.6M8 11.2v.6" stroke="#fff" stroke-width="1.5"/></svg>';
  if(s==="completed") return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="var(--tx2)" stroke-width="1.5"/><path d="M5.3 8.2l1.8 1.8 3.6-3.8" fill="none" stroke="var(--tx2)" stroke-width="1.5"/></svg>';
  return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="var(--tx3)" stroke-width="1.5"/><path d="M4 12L12 4" stroke="var(--tx3)" stroke-width="1.5"/></svg>';
}
function stTag(s){ return '<span class="st">'+stIcon(s)+JSTATE[s].t+'</span>'; }
function jTag(r){ return (r.st==="running"||r.st==="serving")&&jstopping(r.j)?'<span class="st">'+stIcon("cancelled")+'Stopping</span>':stTag(r.st); }
function barStyle(r){ return r.st==="failed"?"background:var(--badc)":/completed|cancelled/.test(r.st)?"background:var(--tx3)":""; }

/* the table */
var JTABS=[["all","All",function(){return true}],["running","Running",function(r){return /running|serving/.test(r.st)}],["queued","Queued",function(r){return r.st==="queued"}],["completed","Completed",function(r){return r.st==="completed"}],["failed","Failed",function(r){return r.st==="failed"}],["cancelled","Cancelled",function(r){return r.st==="cancelled"}]];
function jvisible(rows){
  var t=JTABS.filter(function(x){return x[0]===JS.tab})[0][2], q=JS.q.trim().toLowerCase();
  var r=(rows||jrows()).filter(function(x){ return t(x)&&(!JS.kinds.length||JS.kinds.indexOf(x.kind)>=0)&&(!q||(x.name+" "+x.kind+" "+x.id+" "+x.part+" "+((x.run&&x.run.name)||"")).toLowerCase().indexOf(q)>=0); });
  var k=JS.sort.k, d=JS.sort.dir, val=function(x){ return k==="state"?JSTATE[x.st].o:k==="secs"?(x.secs==null?-1:x.secs):x[k]; };
  r.sort(function(a,b){ var x=val(a), y=val(b); return (x>y?1:x<y?-1:0)*d || (b.id-a.id); });
  return r;
}
/* The selected filter's pill glides to the tab you pick. Lists rebuild their tabs on every refresh, so the pill starts where
   it last was (kept on the container) and slides from there. */
function cink(c){ if(!c||!c.isConnected) return; var on=c.querySelector("button.on,button[aria-selected=true]"); if(!on||!on.offsetWidth) return;
  var i=c.querySelector(":scope>.cink"), x=on.offsetLeft, w=on.offsetWidth;
  var D=220, now=performance.now();
  if(!i){ i=document.createElement("span"); i.className="cink"; i.setAttribute("aria-hidden","true");
    if(c._gw!=null){                                   /* rebuilt mid-slide: carry on from where the pill is now */
      var p=c._t0!=null?Math.min(1,(now-c._t0)/D):1, e=1-Math.pow(1-p,3), fx=c._fx+(c._gx-c._fx)*e, fw=c._fw+(c._gw-c._fw)*e;
      i.style.transition="none"; i.style.width=fw+"px"; i.style.transform="translateX("+fx+"px)";
      c.insertBefore(i,c.firstChild); void i.offsetWidth;
      if(p<1){ var left=Math.max(60,D*(1-p)); i.style.transition="transform "+left+"ms cubic-bezier(.2,0,.38,.9),width "+left+"ms cubic-bezier(.2,0,.38,.9)"; i.style.width=c._gw+"px"; i.style.transform="translateX("+c._gx+"px)"; }
      else i.style.transition="";
    } else c.insertBefore(i,c.firstChild);
    c.classList.add("glide"); }
  if(c._gx===x&&c._gw===w&&i.style.width) return;
  var cur=i.getBoundingClientRect(), base=c.getBoundingClientRect();
  c._fx=c._gx!=null?cur.left-base.left-c.clientLeft+c.scrollLeft:x; c._fw=c._gw!=null?cur.width:w; c._t0=now;
  i.style.transition=""; c._gx=x; c._gw=w; i.style.width=w+"px"; i.style.transform="translateX("+x+"px)"; }
/* Numbers on Home and Jobs roll like an odometer from the old value to the new one. The real text stays for screen readers. */
var ODO_SEL="#k-run,#k-q,#k-f,#k-a,#sumrow .gv,.vnum", ODO_PREV={};
function odoKey(el){ if(el.id) return el.id; var g=el.closest(".gl"), k=g&&g.querySelector(".gk"); return k?"gl:"+k.firstChild.textContent:null; }
function odoFill(el){
  if(el._odo!=null&&el.innerHTML===el._odo) return;
  var key=odoKey(el), text=el.textContent, digits=(text.match(/\d/g)||[]).join(""); if(!key||!digits) return;
  var prev=ODO_PREV[key]!=null?ODO_PREV[key]:digits.replace(/\d/g,"0"); ODO_PREV[key]=digits;
  var walk=document.createTreeWalker(el,NodeFilter.SHOW_TEXT), nodes=[], n; while((n=walk.nextNode())) if(/\d/.test(n.nodeValue)&&!n.parentNode.closest(".vh,small")) nodes.push(n);
  var idx=(nodes.length?(nodes[0].nodeValue.match(/\d/g)||[]).length:0), moves=[];
  if(!nodes.length) return;
  var t=nodes[0], frag=document.createDocumentFragment(), live=document.createElement("span"); live.className="vh"; live.textContent=t.nodeValue; frag.appendChild(live);
  var shown=document.createElement("odo-w"); shown.setAttribute("aria-hidden","true"); frag.appendChild(shown);
  var mine=(t.nodeValue.match(/\d/g)||[]).join(""), j=mine.length, ws=t.nodeValue.match(/^(\s*)([\s\S]*?)(\s*)$/);
  if(ws[1]) frag.insertBefore(document.createTextNode(ws[1]),shown); if(ws[3]) frag.appendChild(document.createTextNode(ws[3]));   /* spaces stay outside the box */
  ws[2].split("").forEach(function(ch){
    if(!/\d/.test(ch)){ shown.appendChild(document.createTextNode(ch)); return; }
    j--; var from=+(prev.charAt(prev.length-1-j)||0), to=+ch, o=document.createElement("odo-d"), st=document.createElement("odo-s");
    for(var d=0;d<10;d++){ var i=document.createElement("i"); i.textContent=d; st.appendChild(i); }
    st.style.transition="none"; st.style.transform="translateY("+(-1.15*from)+"em)"; o.appendChild(st); shown.appendChild(o); moves.push([st,to]);
  });
  t.parentNode.replaceChild(frag,t);
  void el.offsetWidth; moves.forEach(function(m){ m[0].style.transition=""; m[0].style.transform="translateY("+(-1.15*m[1])+"em)"; });
  el._odo=el.innerHTML;
}
new MutationObserver(function(ms){ var seen=[];
  ms.forEach(function(m){ var t=m.target.nodeType===1?m.target:m.target.parentNode; if(!t||!t.closest) return;
    var hit=t.closest(ODO_SEL); if(hit&&seen.indexOf(hit)<0) seen.push(hit);
    if(t.querySelectorAll) t.querySelectorAll(ODO_SEL).forEach(function(x){ if(seen.indexOf(x)<0) seen.push(x); }); });
  seen.forEach(odoFill); }).observe(document.body,{subtree:true,childList:true,characterData:true});
/* Each list page remembers its search text and tab in this browser, and puts them back the next time the page is opened. */
var FSEARCH=["q","jq","depq","readyq","ejq","mq","dq"];
function tabKey(b){ for(var i=0;i<b.attributes.length;i++){ var a=b.attributes[i]; if(/^data-/.test(a.name)) return [a.name,a.value]; } return null; }
document.addEventListener("input",function(e){ var t=e.target; if(t&&FSEARCH.indexOf(t.id)>=0){ try{ localStorage.setItem("exa-fq-"+t.id,t.value); }catch(x){} } });
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest(".tabs button"), c=b&&b.closest(".tabs"); if(!c||!c.id||!e.isTrusted) return; var k=tabKey(b); if(k){ try{ localStorage.setItem("exa-ft-"+c.id,JSON.stringify(k)); }catch(x){} } });
function restoreTab(c){ if(!c.id||c._restored||!c.querySelector("button")) return; c._restored=true;
  var k=null; try{ k=JSON.parse(localStorage.getItem("exa-ft-"+c.id)||"null"); }catch(x){} if(!k) return;
  var b=c.querySelector("button["+k[0]+'="'+String(k[1]).replace(/"/g,'')+'"]'); if(b&&!b.classList.contains("on")) b.click(); }
function restoreSearch(){ if(restoreSearch.done) return; restoreSearch.done=true;
  FSEARCH.forEach(function(id){ var el=document.getElementById(id), v=null; try{ v=localStorage.getItem("exa-fq-"+id); }catch(x){} if(el&&v){ el.value=v; el.dispatchEvent(new Event("input",{bubbles:true})); } }); }
(function(){ var q=0; function all(){ q=0; if(state){ restoreSearch(); document.querySelectorAll(".tabs").forEach(restoreTab); } document.querySelectorAll(".tabs").forEach(cink); }
  function soon(){ if(!q) q=requestAnimationFrame(all); }
  new MutationObserver(function(ms){ for(var k=0;k<ms.length;k++){ var t=ms[k].target; if(t.closest&&t.closest(".tabs")||t.querySelector&&t.querySelector(".tabs")){ soon(); return; } } })
    .observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:["class","hidden","aria-selected"]});
  window.addEventListener("resize",soon); soon(); })();
function drawTabs(rows){
  $("#stabs").innerHTML=JTABS.map(function(t){ var n=rows.filter(t[2]).length;
    return '<button role="tab" data-t="'+t[0]+'" aria-selected="'+(JS.tab===t[0])+'" class="'+(JS.tab===t[0]?"on":"")+'">'+t[1]+'<span class="n">'+n+'</span></button>'; }).join("");
  cink($("#stabs"));
}
function setTab(t){ JS.tab=t; JS.page=0; drawJobs(true); }
function drawJobs(anim){
  var all=jrows(), r=jvisible(all), pages=Math.max(1,Math.ceil(r.length/pgSize("j")));
  if(JS.page>=pages) JS.page=pages-1;
  var from=JS.page*pgSize("j"), part=r.slice(from,from+pgSize("j"));
  drawTabs(all);
  $("#rows").innerHTML=part.length?part.map(function(x,i){
    var p=jprog(x), chk=!!JS.checked[x.id];
    var g=jstage(x);
    var prog=g&&g.i<4?'<div class="prog">'+(g.i===2&&p?'<div class="meter"><i style="width:'+(p.p*100).toFixed(1)+'%;'+barStyle(x)+'"></i></div>':'')+'<span class="ell" title="'+esc(g.label)+'">'+esc(g.i===2&&p?p.t:g.label)+'</span></div>':
      p?'<div class="prog"><div class="meter"><i style="width:'+(p.p*100).toFixed(1)+'%;'+barStyle(x)+'"></i></div><span>'+esc(p.t)+'</span></div>':'<span class="sb">'+esc(jstatus(x))+'</span>';
    return '<tr data-id="'+x.id+'" class="'+(JS.sel===x.id?"on ":"")+(anim?"in":"")+'" style="'+(anim?"animation-delay:"+Math.min(i*18,180)+"ms":"")+'" aria-selected="'+(JS.sel===x.id)+'">'+
      '<td class="cb"><input type="checkbox" data-c="'+x.id+'" aria-label="Select '+esc(x.name)+'"'+(chk?" checked":"")+'></td>'+
      '<td class="c-status">'+jTag(x)+'</td>'+
      '<td class="c-name"><span class="nm">'+esc(x.name)+'</span><span class="sb" title="'+esc(jsub(x))+'">'+esc(jsub(x))+'</span></td>'+
      '<td class="c-kind">'+esc(x.kind)+'</td>'+
      '<td class="c-prog">'+prog+'</td>'+
      '<td class="r mono">'+(x.secs==null?"–":hms(x.secs))+'</td>'+
      '<td class="jidc">'+x.id+'<button type="button" class="jdel jcp" data-jcp="'+x.id+'" aria-label="Copy job ID '+x.id+'" title="Copy job ID">'+ic("copy")+'</button>'+(/running|serving|queued/.test(x.st)?'<span class="jdel0"></span>':'<button type="button" class="jdel" data-jdel="'+x.id+'" aria-label="Remove job '+x.id+' from the list" title="Remove from the list. Its log, files and MLflow run stay.">'+ic("trash")+'</button>')+'</td>'+
      '</tr>';
  }).join(""):'<tr><td colspan="7" class="xempty">'+(all.length?'<b>No jobs match</b>Clear the filter or pick another tab.':
      '<b>No jobs yet</b>Start one from Training, Datasets or Evaluation. Jobs from the last 24 hours are listed here.')+'</td></tr>';
  $("#pgz").innerHTML=pgSel("j");
  $("#pgc").textContent=r.length?(from+1)+"–"+(from+part.length)+" of "+r.length+(r.length===1?" item":" items"):"0 items";
  $("#pgn").textContent=(JS.page+1)+" of "+pages+(pages===1?" page":" pages");
  $("#pgprev").disabled=JS.page===0; $("#pgnext").disabled=JS.page>=pages-1; $("#pgprev").closest(".pg").hidden=pages<2;
  pgFit();
  syncChecks(r);
  document.querySelectorAll("#jobs th.sortable").forEach(function(th){ if(th.getAttribute("data-k")===JS.sort.k) th.setAttribute("aria-sort",JS.sort.dir>0?"ascending":"descending"); else th.removeAttribute("aria-sort"); });
}
function syncChecks(r){
  r=r||jvisible(); var ids=r.map(function(x){return x.id}), live={}; jrows().forEach(function(x){ live[x.id]=1; });
  Object.keys(JS.checked).forEach(function(k){ if(!live[k]) delete JS.checked[k]; });
  var n=ids.filter(function(i){return JS.checked[i]}).length, all=$("#cball");
  all.checked=n>0&&n===ids.length; all.indeterminate=n>0&&n<ids.length;
  var c=Object.keys(JS.checked).filter(function(k){return JS.checked[k]}).length;
  $("#batch").classList.toggle("on",c>0);
  if(c){ $("#bcnt").textContent=c+(c===1?" item":" items")+" selected"; } else JS.batchArmed=0;
  $("#b-bcancel").textContent=JS.batchArmed&&Date.now()<JS.batchArmed?"Click again to cancel":"Cancel jobs";
}
function markSel(){ document.querySelectorAll("#rows tr[data-id]").forEach(function(tr){ var on=Number(tr.getAttribute("data-id"))===JS.sel; tr.classList.toggle("on",on); tr.setAttribute("aria-selected",on); }); }

/* key numbers, the failed-job note, the node map */
function drawKpis(rows){
  var s=state||{}, run=rows.filter(function(r){return r.st==="running"||r.st==="serving"}), q=rows.filter(function(r){return r.st==="queued"}), f=rows.filter(function(r){return r.st==="failed"&&!r.fixed&&(!r.end||Date.now()-r.end<864e5)});   /* the list keeps weeks of jobs; this tile counts the last day */
  var nodes=run.reduce(function(a,r){return a+r.nodes},0);
  $("#k-run").textContent=run.length; $("#k-run-s").textContent=run.length?"Using "+nodes+(nodes===1?" node":" nodes")+(GPN?", "+nodes*GPN+" GPUs":""):"Nothing running";
  var soon=q.map(function(r){ return r.j.start_est?Date.parse(r.j.start_est):NaN; }).filter(function(t){return !isNaN(t)}).sort()[0];
  $("#k-q").textContent=q.length; $("#k-q-s").textContent=!q.length?"Nothing waiting":soon?"Next start about "+when(soon):"Start time not known yet";
  $("#k-f").textContent=f.length; $("#k-f-s").innerHTML=f.length?'<a href="#" data-tab="failed">Show failed jobs</a>':"None";
  var c=s.credits, T=s.totals||{}, big=function(v){ return Math.round(+v||0).toLocaleString("en-US"); };
  if(c&&!c.error&&c.used!=null){
    $("#k-a-l").textContent=(c.unit?c.unit.charAt(0).toUpperCase()+c.unit.slice(1):"Allocation"); $("#k-a-l").title="Account "+c.account;
    if(c.total){ var pc=Math.min(100,100*c.used/c.total);
      $("#k-a").innerHTML=big(c.used)+' <small>of '+big(c.total)+'</small>';
      $("#k-a-m").hidden=false; $("#k-a-m").setAttribute("aria-valuenow",Math.round(pc)); $("#k-a-m").setAttribute("aria-label",Math.round(pc)+" percent of the allocation used"); $("#k-a-m").firstChild.style.width=pc.toFixed(1)+"%";
      $("#k-a-s").textContent=big(c.free)+" "+(c.unit||"")+" left";
    } else { $("#k-a").innerHTML=big(c.used)+' <small>used</small>'; $("#k-a-m").hidden=true; $("#k-a-s").textContent="No limit set"; }
  } else {
    $("#k-a-l").textContent="GPUs in use"; $("#k-a").innerHTML=(T.gpus||0)+' <small>GPUs</small>'; $("#k-a-m").hidden=true;
    $("#k-a-s").textContent=T.gpu_util!=null?"Busy "+T.gpu_util+"% on average":"Allocation not reported by this cluster";
  }
  JS.failed=f.slice().sort(function(a,b){return b.id-a.id}).filter(function(r){ return bellCleared().indexOf(r.id)<0; });
  var unread=JS.failed.filter(function(r){ return r.id>bellSeen(); }).length;
  $("#bell-n").hidden=!unread; $("#bellbtn").setAttribute("aria-label",unread?unread+" new failed job"+(unread>1?"s":""):"Notifications");
}
/* Notifications you clear stay cleared in this browser; the jobs themselves stay in the Jobs list. */
function bellCleared(){ try{ return JSON.parse(localStorage.getItem("exaai-bell-cleared")||"[]"); }catch(e){ return []; } }
function bellClear(ids){ var c=bellCleared(); ids.forEach(function(i){ if(c.indexOf(i)<0) c.push(i); }); try{ localStorage.setItem("exaai-bell-cleared",JSON.stringify(c.slice(-300))); }catch(e){}
  JS.failed=(JS.failed||[]).filter(function(r){ return ids.indexOf(r.id)<0; }); var p=$("#pop"); if(popFor&&popFor.id==="bellbtn") p.innerHTML=bellMenu(); }
function bellGone(el,dir){ var id=Number(el.getAttribute("data-bid")); el.style.transition="transform .2s ease,opacity .2s ease"; el.style.transform="translateX("+(dir<0?-110:110)+"%)"; el.style.opacity="0";
  setTimeout(function(){ el.style.transition="height .18s ease"; el.style.height=el.offsetHeight+"px"; void el.offsetHeight; el.style.height="0"; setTimeout(function(){ bellClear([id]); },180); },200); }
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#pop [data-bclear]"); if(!b) return; e.stopImmediatePropagation(); e.preventDefault();
  var v=b.getAttribute("data-bclear"); if(v==="all") bellClear((JS.failed||[]).map(function(r){return r.id})); else bellGone(b.closest(".bnote"),-1); },true);
(function(){ var sw=null;                                 /* swipe a notification sideways to clear it */
  document.addEventListener("pointerdown",function(e){ var n=e.target.closest&&e.target.closest("#pop .bnote"); if(!n||e.target.closest("[data-bclear]")) return; sw={n:n,x:e.clientX,dx:0}; window.BELL_SWIPE=true; },true);
  document.addEventListener("pointermove",function(e){ if(!sw) return; sw.dx=e.clientX-sw.x; if(Math.abs(sw.dx)>6){ sw.n.classList.add("swiping"); sw.n.style.transform="translateX("+sw.dx+"px)"; sw.n.style.opacity=String(Math.max(.2,1-Math.abs(sw.dx)/260)); } },true);
  document.addEventListener("pointerup",function(){ if(!sw) return; var s=sw; sw=null; setTimeout(function(){ window.BELL_SWIPE=false; },400);
    if(Math.abs(s.dx)>90) { s.n._swiped=true; bellGone(s.n,s.dx); }
    else { s.n.style.transition="transform .15s ease,opacity .15s ease"; s.n.style.transform=""; s.n.style.opacity=""; setTimeout(function(){ s.n.style.transition=""; s.n.classList.remove("swiping"); },160); if(Math.abs(s.dx)>6) s.n._swiped=true; } },true);
  document.addEventListener("click",function(e){ var n=e.target.closest&&e.target.closest("#pop .bnote");
    if((n&&n._swiped)||window.BELL_SWIPE){ if(n) n._swiped=false; e.stopImmediatePropagation(); e.preventDefault(); } },true);   /* the click that ends a swipe does nothing else */
})();
function bellSeen(){ try{ return Number(localStorage.getItem("exaai-bell-seen"))||0; }catch(e){ return 0; } }
function bellMenu(){
  var f=JS.failed||[], seen=bellSeen();
  var h='<div class="pmh bhead"><span>Notifications</span>'+(f.length?'<button type="button" class="blink" data-bclear="all">Clear all</button>':'')+'</div>'+(f.length?f.slice(0,5).map(function(r){
    var why=((r.j.reason||[])[0]&&plainWhy(r.j.reason[0]))||jstatus(r);
    return '<div class="bnote" data-bid="'+r.id+'"><button type="button" class="bx" data-bclear="'+r.id+'" aria-label="Clear this notification" title="Clear">&times;</button><button type="button" class="two xmi'+(r.id>seen?" unread":"")+'" role="menuitem" data-jopen="'+r.id+'"><span class="pic"><svg class="ic" style="color:var(--bad)"><use href="#i-err"/></svg></span><span>'+esc(r.name)+' failed <span class="muted">#'+r.id+'</span><span class="d">'+esc(why.length>110?why.slice(0,107)+"…":why)+'</span></span></button></div>';
  }).join(""):'<div class="pmh" style="text-transform:none;padding-bottom:12px">Nothing new. Failed jobs of the last 24 hours show here.</div>');
  if(f.length>5||f.length) h+='<hr><button type="button" class="xmi" role="menuitem" data-tab="failed">Show all failed jobs'+(f.length>5?" ("+f.length+")":"")+'</button>';
  try{ if(f.length) localStorage.setItem("exaai-bell-seen",String(f[0].id)); }catch(e){}
  $("#bell-n").hidden=true; $("#bellbtn").setAttribute("aria-label","Notifications");
  return h;
}
function drawNote(rows){
  var f=rows.filter(function(r){return r.st==="failed"&&!r.fixed}).sort(function(a,b){return b.id-a.id})[0], n=$("#fnote");
  if(!f||String(f.id)===JS.dismissed){ n.classList.add("gone"); return; }
  var why=((f.j.reason||[])[0]&&plainWhy(f.j.reason[0]))||FAIL_LABEL[f.j.state]||"It stopped with exit code "+String(f.j.exit_code||"?").split(":")[0]+".";
  $("#fnote-t").innerHTML='<b>Job failed</b>'+esc(f.name)+' (#'+f.id+'): '+esc(why);
  $("#fnote-v").setAttribute("data-jopen",f.id); $("#fnote-x").setAttribute("data-id",f.id);
  n.classList.remove("gone");
}
function loadGpus(){
  fetch("api/gpus",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){return r.json()}).then(function(d){ JS.gpus=d; drawNodes(); keep("gpus",d); }).catch(function(){});
}
function expandHosts(list){              // Slurm's short form, gpu[001-003,007],cpu5 -> gpu001 gpu002 gpu003 gpu007 cpu5
  var out=[], re=/([^,\[]+)(?:\[([^\]]+)\])?/g, m;
  while((m=re.exec(list))){ if(!m[1]&&!m[2]) break; if(!m[2]){ out.push(m[1]); continue; }
    m[2].split(",").forEach(function(r){ var ab=r.split("-"), a=parseInt(ab[0],10), b=ab.length>1?parseInt(ab[1],10):a, w=ab[0].length;
      for(var i=a;i<=b&&out.length<5000;i++){ var t=String(i); while(t.length<w) t="0"+t; out.push(m[1]+t); } });
    if(list.charAt(re.lastIndex)===",") re.lastIndex++; }
  return out;
}
/* squares as large as the card allows: fill its width, at most about 150 px tall */

/* ---- Resizable side menu and side panels: drag their inner edge; the width is kept for next time. ---- */
(function(){
  var KEY={navw:"exaai.navw",panw:"exaai.panw"}, LIM={navw:[160,360],panw:[320,960]}, root=document.documentElement;
  function setW(k,w){ var l=LIM[k]; if(k==="panw") l=[l[0],Math.max(l[0],Math.min(l[1],window.innerWidth-420))]; w=Math.round(Math.max(l[0],Math.min(l[1],w))); root.style.setProperty("--"+k,w+"px"); return w; }
  Object.keys(KEY).forEach(function(k){ var v=parseInt(localStorage.getItem(KEY[k])||"",10); if(v) setW(k,v); });
  function edgeOf(e){
    var sn=document.getElementById("sidenav"), b=document.body;
    if(sn&&!b.classList.contains("rail")&&!b.classList.contains("open")&&!b.classList.contains("ropen")){ var r=sn.getBoundingClientRect(); if(e.clientX<=r.right&&e.clientX>=r.right-6&&e.clientY>=r.top) return {k:"navw",el:sn}; }
    var ps=[document.getElementById("panel"),document.getElementById("rpanel")];
    for(var i=0;i<ps.length;i++){ var p=ps[i]; if(!p||getComputedStyle(p).visibility==="hidden") continue; var q=p.getBoundingClientRect(); if(q.width&&e.clientX>=q.left&&e.clientX<=q.left+6&&e.clientY>=q.top&&e.clientY<=q.bottom) return {k:"panw",el:p}; }
    return null;
  }
  var drag=null;
  document.addEventListener("pointerdown",function(e){ if(e.button!==0) return; var d=edgeOf(e); if(!d) return;
    e.preventDefault(); e.stopPropagation(); drag=d; document.body.classList.add("edgedrag"); try{ e.target.setPointerCapture(e.pointerId); }catch(x){} },true);
  document.addEventListener("pointermove",function(e){ if(!drag) return;
    drag.w=drag.k==="navw"?setW("navw",e.clientX-drag.el.getBoundingClientRect().left):setW("panw",window.innerWidth-e.clientX); });
  document.addEventListener("pointerup",function(){ if(!drag) return; if(drag.w) localStorage.setItem(KEY[drag.k],drag.w); drag=null; document.body.classList.remove("edgedrag"); window.dispatchEvent(new Event("resize")); });
  document.addEventListener("click",function(e){ if(document.body.classList.contains("edgedrag")){ e.stopPropagation(); e.preventDefault(); } },true);
  document.addEventListener("dblclick",function(e){ var d=edgeOf(e); if(!d) return; root.style.removeProperty("--"+d.k); localStorage.removeItem(KEY[d.k]); window.dispatchEvent(new Event("resize")); },true);
})();
function fitNodes(n){
  var g=$("#ngrid"); if(!g||!n||!g.parentNode.clientWidth) return;
  var cs=getComputedStyle(g.parentNode), W=Math.max(60,g.parentNode.clientWidth-parseFloat(cs.paddingLeft||0)-parseFloat(cs.paddingRight||0)), H=150, best=4, cols=Math.max(1,Math.floor((W+2)/6));
  for(var sz=16;sz>=4;sz--){ var gap=sz>=8?2:1, c=Math.max(1,Math.floor((W+gap)/(sz+gap))), r=Math.ceil(n/c); if(r*(sz+gap)-gap<=H){ best=sz; cols=c; break; } }
  var gp=best>=8?2:1;
  g.style.gridTemplateColumns="repeat("+cols+","+best+"px)"; g.style.gap=gp+"px";
  g.classList.toggle("dense",best<8);
}
window.addEventListener("resize",function(){ var g=$("#ngrid"); if(g) fitNodes(g.children.length); });
/* The card also narrows when the side panel opens or the menu folds, without a window resize: fit the squares again then. */
if(window.ResizeObserver) window.addEventListener("DOMContentLoaded",function(){ var g=$("#ngrid"); if(g&&g.parentNode) var t=0; new ResizeObserver(function(){ clearTimeout(t); t=setTimeout(function(){ if(g.children.length) fitNodes(g.children.length); },260); }).observe(g.parentNode); });   /* once the panel has finished sliding, not on every frame of it */
document.addEventListener("change",function(e){ if(e.target&&e.target.id==="npart"){ try{ localStorage.setItem("exa-npart",e.target.value); }catch(x){} drawNodes(); } });
/* the partition shown when none was picked: the one the largest jobs go to (from the cluster profile), else the one with the most GPUs */
function defPart(ps){
  var big=ps.filter(function(x){return x.min_nodes!=null}).sort(function(a,b){return b.min_nodes-a.min_nodes})[0];
  return big||ps.slice().sort(function(a,b){return b.gpus-a.gpus})[0];
}
function drawNodes(){
  var d=JS.gpus, ps=((d&&d.partitions)||[]).filter(function(p){return p.up&&p.gpus});
  if(!ps.length){ $("#nhd").removeAttribute("data-k"); $("#nhd").textContent=d?"No GPU partition found":"Updating…"; $("#ngrid").innerHTML=""; $("#cfree").textContent=d?"GPUs: not known":"GPUs: asking…"; return; }
  var want=""; try{ want=localStorage.getItem("exa-npart")||""; }catch(e){}
  var p=ps.filter(function(x){return x.partition===want})[0]||defPart(ps);
  var held=p.reserved_nodes||0, total=p.free_nodes+held+p.busy_nodes+p.down_nodes;
  var mine=Math.min(p.busy_nodes,jrows().filter(function(r){return (r.st==="running"||r.st==="serving")&&r.part===p.partition}).reduce(function(a,r){return a+r.nodes},0));
  var m={me:mine,other:p.busy_nodes-mine,free:p.free_nodes,held:held,down:p.down_nodes}, per=total>128?4:1, cells=[];
  var gpu=(p.gpus_per_node?p.gpus_per_node+" × ":"")+(p.gpu_name||"GPU"), nn=p.node_names;
  var LBL=[["me","Your jobs"],["other","Other users"],["free","Idle"],["held","Reserved"],["down","Down or drained"]];
  if(nn){                                                     // real node names: each square names its nodes
    var own={}; jrows().forEach(function(r){ if((r.st==="running"||r.st==="serving")&&r.j&&r.j.node_list) expandHosts(r.j.node_list).forEach(function(h){ own[h]=1; }); });
    var by={me:(nn.busy||[]).filter(function(h){return own[h]}),other:(nn.busy||[]).filter(function(h){return !own[h]}),free:nn.free||[],held:nn.reserved||[],down:nn.down||[]};
    total=by.me.length+by.other.length+by.free.length+by.held.length+by.down.length; per=total>512?Math.ceil(total/512):1;   // one square per node up to 512 nodes
    // squares in node order (gpu001, gpu002 …), each coloured by its node's state; a square of several nodes takes the most common state
    var all=[], name={}, rank={me:0,other:1,held:2,down:3,free:4};
    LBL.forEach(function(k){ name[k[0]]=k[1]; by[k[0]].forEach(function(h){ all.push([h,k[0]]); }); });
    var key=function(h){ return h.replace(/\d+/g,function(d){ return ("0000000000"+d).slice(-10); }); };
    all.sort(function(a,b){ var x=key(a[0]), y=key(b[0]); return x<y?-1:x>y?1:0; });
    for(var i=0;i<all.length;i+=per){
      var grp=all.slice(i,i+per), cnt={}, best=null;
      grp.forEach(function(g){ cnt[g[1]]=(cnt[g[1]]||0)+1; });
      Object.keys(cnt).forEach(function(k){ if(best===null||cnt[k]>cnt[best]||(cnt[k]===cnt[best]&&rank[k]<rank[best])) best=k; });
      cells.push([best,grp.map(function(g){ return g[0]+(per>1?" ("+name[g[1]].toLowerCase()+")":""); }).join(", ")+(per>1?"":" · "+name[best])]);
    }
  } else LBL.forEach(function(k){ for(var i=0;i<Math.round(m[k[0]]/per);i++) cells.push([k[0],k[1]+(per>1?" · "+per+" nodes":"")]); });
  fitNodes(cells.length);
  $("#ngrid").innerHTML=cells.map(function(c,i){ return '<div class="nd '+c[0]+'" style="animation-delay:'+(i%16*12+Math.floor(i/16)*30)+'ms" title="'+esc(c[1]+" · "+gpu)+'"></div>'; }).join("");
  $("#ngrid").setAttribute("aria-label","Nodes of "+p.partition+": "+m.me+" yours, "+m.other+" other users, "+m.free+" idle, "+m.held+" reserved, "+m.down+" down");
  var nk=ps.map(function(x){return x.partition}).join(",")+"|"+p.partition;
  if($("#nhd").getAttribute("data-k")!==nk||!$("#nhdn")){             // rebuilt only when the partitions change: an open list stays open
    $("#nhd").innerHTML=(ps.length>1?'<select id="npart" aria-label="Partition shown">'+ps.map(function(x){ return '<option'+(x===p?' selected':'')+'>'+esc(x.partition)+'</option>'; }).join("")+'</select>':esc(p.partition))+' · <span id="nhdn"></span>';
    $("#nhd").setAttribute("data-k",nk);
  }
  $("#nhdn").textContent=total+" nodes";
  $("#nhd").title=p.partition+": "+total+" nodes, "+(p.gpus_per_node?p.gpus_per_node+" × ":"")+(p.gpu_name||"GPU")+" each";
  $("#n-per").textContent=per>1?"1 square = "+per+" nodes":"";
  $("#n-me").textContent=m.me; $("#n-ot").textContent=m.other; $("#n-fr").textContent=m.free; $("#n-rs").textContent=m.held; $("#n-dn").textContent=m.down;
  var big=defPart(ps); JS.gsum={f:big.free_gpus,g:big.gpus,p:big.partition};   /* Home shows the partition the largest jobs use, whatever the node map shows */
  if(state) renderSide();
  $("#cfree").innerHTML='<b>'+big.free_gpus.toLocaleString()+'</b> free<span class="gof"> / '+big.gpus.toLocaleString()+' GPUs</span>';
  var gf=$("#gmfill"); if(gf){ var sh=big.gpus?big.free_gpus/big.gpus:0; gf.style.width=(sh>0?Math.max(6,sh*100):0).toFixed(1)+"%"; gf.parentNode.classList.toggle("none",!big.free_gpus); }
  $("#gpubtn").removeAttribute("title");
}
function renderJobsPage(){
  var s=state||{}, rows=jrows();
  drawKpis(rows); drawNote(rows); drawJobs(false); drawNodes();
  if(JS.sel!=null&&!jrow(JS.sel)) jselect(null); else if(JS.sel!=null) drawPanel(true);
}

/* the details panel */
function jtabs(r){ var t=["Summary"]; if(r.st==="running"&&(r.j.nodes||[]).length) t.push("Nodes"); if(r.st==="running"&&r.j.linked&&(r.j.kind||"train")==="train") t.push("Metrics"); t.push("Timeline"); t.push("Logs"); return t; }
function kvList(rows){ return '<dl>'+rows.filter(function(x){return x[1]!=null&&x[1]!==""}).map(function(x){return '<dt>'+x[0]+'</dt><dd>'+x[1]+'</dd>'}).join("")+'</dl>'; }
function mcards(list){ list=list.filter(function(c){return c[1]!=null}); if(!list.length) return ""; return '<div class="blk"><div class="mgrid three">'+list.map(function(c){return '<div class="mcard"><div class="k">'+c[0]+'</div><div class="v">'+c[1]+'</div></div>'}).join("")+'</div></div>'; }
function jlinks(r){
  var out={};
  var mlOk=!(PROXY&&!((state||{}).portal||{}).mlflow);
  if(r.run&&r.run.run_id&&r.run.experiment_id&&mlOk) out.mlflow=runUrl(r.run);
  else if(mlOk&&r.k==="train"&&r.st==="running"&&(state||{}).mlflow!==false){ var lastRun=((state||{}).runs||[]).filter(function(x){return x.experiment_id}).sort(function(a,b){return (b.started||0)-(a.started||0)})[0];
    out.mlflow=lastRun?MLFLOW+"#/experiments/"+lastRun.experiment_id+"?searchFilter="+encodeURIComponent("tags.slurm_job = '"+r.id+"'"):MLFLOW; out.mlflowWait=true; }   /* the run is created once Ray's workers are up (about 2 min): MLflow opens at once, then the link moves to the run */
  if(!PROXY&&r.st==="running"&&r.k==="train"&&r.j.linked) out.ray="http://job-"+r.id+".localhost:"+PORT+"/";
  return out;
}
function jsummary(r){
  var j=r.j, t=j.train||{}, h="", p=jprog(r), L=jlinks(r), g=jstage(r);
  if(g&&g.i<4) h+='<div class="blk">'+jstepsBig(g)+'</div>';
  if(p&&r.k==="train"){
    var right=r.st==="running"?(t.eta_s!=null?"Finishes about "+when(Date.now()+t.eta_s*1000):"Finish time after a few steps"):r.st==="queued"?"Not started":JSTATE[r.st].t;
    h+='<div class="blk"><div class="big"><b>'+Math.round(p.p*100)+'%</b><span>'+esc(p.t)+'</span></div><div class="pbar'+(r.st==="failed"?" bad":/completed|cancelled/.test(r.st)?" done":"")+'"><i style="width:'+(p.p*100).toFixed(1)+'%"></i></div><div class="pmeta"><span>Elapsed '+(r.st==="running"?liveHms(r.secs):hms(r.secs))+'</span><span>'+esc(right)+'</span></div></div>';
  } else if((r.st==="running"||r.st==="serving")&&j.limit_s){
    var used=Math.min(1,(j.elapsed_s||0)/j.limit_s);
    h+='<div class="blk"><div class="big"><b>'+liveHms(j.elapsed_s,j.limit_s)+'</b><span>of '+dur(j.limit_s)+' time limit</span></div><div class="pbar" data-live="1"><i style="width:'+(used*100).toFixed(1)+'%"></i></div></div>';
  }
  if(r.k==="train"&&(t.loss!=null||t.tok_s!=null)){
    h+='<div class="blk"><h3>Live numbers<small>from the training log</small></h3></div>'+mcards([
      ["Loss",t.loss!=null?formatNumber(t.loss,3):null],["Eval loss",t.eval_loss!=null?formatNumber(t.eval_loss,3):null],["Eval accuracy",t.eval_acc!=null?formatNumber(100*t.eval_acc,1)+' <small>%</small>':null],
      ["Tokens per second",t.tok_s!=null?big(t.tok_s):null],["MFU",t.mfu!=null?formatNumber(t.mfu,1)+' <small>%</small>':null],["Step time",t.step_s!=null?formatNumber(t.step_s,2)+' <small>s</small>':null]]);
  }
  var sv=j.serve, m=sv&&sv.metrics, sec=function(v){ return v==null?null:(v<10?v.toFixed(1):Math.round(v))+' <small>s</small>'; };
  if(m) h+='<div class="blk"><h3>Endpoint<small>since it started</small></h3></div>'+mcards([["Requests",esc(m.requests)],["Time to first token",sec(m.avg_first_token_s)],["Average response",sec(m.avg_latency_s)],
    ["Tokens per second",m.tokens_per_s!=null?esc(m.tokens_per_s):null],["Errors",esc(m.errors)],["Replicas",sv.replicas_state?esc((sv.replicas_state.RUNNING||0)+" running"):(sv.replicas?esc(sv.replicas):null)]]);
  var hosts=(j.nodes||[]).map(function(n){return n.host});
  h+='<div class="blk"><h3>Details</h3>'+kvList([
    ["Job ID",'<span class="mono">'+r.id+'</span>'],["Kind",esc(r.kind)],["Slurm state",'<span class="mono">'+esc(j.state)+'</span>'+(r.ended&&j.exit_code?' · exit code <span class="mono">'+esc(j.exit_code)+'</span>':'')],
    ["Model",sv&&sv.model?esc(sv.model)+(sv.adapter?" + "+esc(sv.adapter):""):null],["Run",r.run&&r.run.name?esc(r.run.name):null],
    ["Resources",r.nodes?r.nodes+(r.nodes===1?" node":" nodes")+(GPN?" × "+GPN+" GPUs":"")+(r.part?", "+esc(r.part):""):(r.part?esc(r.part):null)],
    ["Nodes",hosts.length?'<span class="mono">'+esc(hosts.join(", "))+'</span>':null],
    ["Time limit",j.limit_s?dur(j.limit_s):null],["Estimated start",r.st==="queued"&&j.start_est&&!isNaN(Date.parse(j.start_est))?when(Date.parse(j.start_est))+" (Slurm's estimate)":null],
    ["Ended",r.end?when(r.end):null],
    ["MLflow run",L.mlflow?'<a href="'+esc(L.mlflow)+'" target="_blank" rel="noopener">'+esc(L.mlflowWait?"Open MLflow":((r.run&&r.run.name)||"Open"))+'</a>'+(L.mlflowWait?' <span class="muted">(the run appears when training starts)</span>':''):null],
    ["Ray Dashboard",L.ray?'<a href="'+esc(L.ray)+'" target="_blank" rel="noopener">Open</a>':null],
    ["Log",j.log?'<span class="mono">'+esc(j.log)+'</span>':null],
    ["Command",jdiag(r).command?cmdLine(jdiag(r).command):null]])+'</div>';
  return h;
}
function jnodes(r){
  var ns=r.j.nodes||[], g=ns.reduce(function(a,n){return Math.max(a,(n.gpus||[]).length)},0)||GPN||1, idx=[];
  for(var i=0;i<g;i++) idx.push(i);
  var col=function(u){ return "var(--h"+Math.min(7,Math.floor((u||0)/12.5))+")"; }, low=[];
  var body=ns.map(function(n,ri){ var us=(n.gpus||[]).map(function(x){return x.util}), have=us.filter(function(u){return u!=null}), avg=have.length?Math.round(have.reduce(function(a,b){return a+b},0)/have.length):null;
    us.forEach(function(u,gi){ if(u!=null&&avg!=null&&avg>40&&u<avg-40) low.push(n.host+" GPU "+gi); });
    return '<span class="n" title="'+esc(n.host)+(n.alive?"":" (not answering)")+'">'+esc(n.host)+'</span>'+idx.map(function(gi){ var u=us[gi];
      return '<span class="c" style="background:'+(u==null?"var(--l3)":col(u))+';animation-delay:'+(ri*40+gi*15)+'ms" title="'+esc(n.host)+' GPU '+gi+': '+(u==null?"no reading":u+"%")+'"></span>'; }).join("")+'<span class="a">'+(avg==null?"–":avg+"%")+'</span>'; }).join("");
  return '<div class="blk"><h3>GPU load<small>refreshed every few seconds</small></h3><div class="heat" style="--g:'+g+'"><span></span>'+idx.map(function(gi){return '<span class="n" style="text-align:center">'+gi+'</span>'}).join("")+'<span class="n" style="text-align:right">avg</span>'+body+
    '</div><div class="ramp"><span>0%</span><span class="r">'+[0,1,2,3,4,5,6,7].map(function(i){return '<i style="background:var(--h'+i+')"></i>'}).join("")+'</span><span>100%</span></div>'+
    (low.length?'<p class="xhint">'+esc(low.slice(0,3).join(", "))+(low.length>1?" are":" is")+' well below the others. If it stays low, check that node.</p>':'')+'</div>';
}
function jlogs(r){
  return '<div class="logbar"><select id="loglevel" aria-label="Which lines"><option value="">All lines</option><option value="W">Warnings and errors</option><option value="E">Errors only</option></select><span class="grow"></span>'+
    '<label><input type="checkbox" id="logfollow"'+(JS.logFollow===false?"":" checked")+'> Follow</label><button class="xbtn ghost sm" id="logcopy" type="button">'+ic("copy")+'Copy</button></div>'+
    '<div class="logfull"><span class="muted" id="logcount">The last 400 lines</span><span class="grow"></span><a href="api/log?job='+encodeURIComponent(r.id)+'&full=1" target="_blank" rel="noopener">View full log'+ic("ext")+'</a><a href="api/log?job='+encodeURIComponent(r.id)+'&full=1&download=1" download>'+ic("down")+'Download</a></div><div class="plog" id="plog" role="log"><div>Loading the log…</div></div>';
}
function paintLog(){
  var box=$("#plog"); if(!box) return;
  if(!JS.logLines){ return; }
  var lvl=($("#loglevel")||{}).value||"", cls=function(l){ return /\b(error|traceback|exception|fatal|killed)\b/i.test(l)?"E":/\bwarn(ing)?\b/i.test(l)?"W":""; };
  var rows=JS.logLines.map(function(l){ return [cls(l),l]; }).filter(function(x){ return !lvl||(lvl==="E"?x[0]==="E":x[0]); });
  box.innerHTML=rows.length?rows.map(function(x){ return '<div class="'+x[0]+'">'+esc(x[1])+'</div>'; }).join(""):'<div>No lines to show.</div>';
  if(!$("#logfollow")||$("#logfollow").checked) box.scrollTop=box.scrollHeight;
}
function loadPanelLog(){
  var id=JS.logFor; if(id==null) return;
  fetch("api/log?job="+encodeURIComponent(id)+"&lines=400",{cache:"no-store"}).then(function(r){return r.json()}).then(function(d){
    if(JS.logFor!==id) return;
    JS.logLines=d.error?[d.error]:(d.lines||[]); paintLog(); var lc=$("#logcount"); if(lc) lc.textContent=d.error?"":(d.lines||[]).length>=400?"The last 400 lines":(d.lines||[]).length+" lines";
  }).catch(function(){ JS.logLines=["The log could not be loaded."]; paintLog(); });
}
function stopPanelLog(){ clearInterval(JS.logTimer); JS.logTimer=null; JS.logFor=null; JS.logLines=null; }
/* Restart: the same training job again from the start, confirmed and sent from the job panel itself */
function inStopped(id){ return !!(pathOpts&&(pathOpts.stopped||[]).some(function(x){ return x.run_id===id; })); }
function canResume(r){ return !!(r.run&&r.run.run_id&&inStopped(r.run.run_id)); }
var rearm={id:null,until:0};
function restartXbtn(r,primary){
  var on=rearm.id===String(r.id)&&Date.now()<rearm.until;
  return '<button class="xbtn'+(primary?"":" x2")+(on?" confirm":"")+'" type="button" data-restart="'+r.id+'" title="'+(r.k==="train"?"Send the same job again from the start: same recipe and node count. Faulty nodes are skipped.":r.k==="serve"?"Start the same endpoint again: same model, settings, partition and time limit.":"Run the same benchmark again: same models, tests and settings.")+'">'+(on?"Click again to restart":"Restart"+ic("redo"))+'</button>';
}
document.addEventListener("click",function(e){
  var b=e.target.closest&&e.target.closest("[data-restart]"); if(!b||b.disabled) return;
  var id=b.getAttribute("data-restart");
  if(b.getAttribute("data-sure")!=="1"&&!(rearm.id===id&&Date.now()<rearm.until)){ rearm={id:id,until:Date.now()+4000}; b.classList.add("confirm"); b.textContent="Click again to restart"; setTimeout(function(){ if(b.isConnected&&rearm.id===id){ rearm={id:null,until:0}; b.classList.remove("confirm"); b.innerHTML="Restart"+(b.classList.contains("small")?"":ic("redo")); } },4000); return; }
  rearm={id:null,until:0}; b.removeAttribute("data-sure"); b.disabled=true; b.innerHTML='<span class="bspin" aria-hidden="true"></span>Restarting…';
  postLaunch({kind:"restart",job:id,action:"start",wait:true}).then(function(r){ var j=r.j||{};
    if(j.ok&&j.job){ toast("Restarted as job "+j.job+".",{check:true}); refresh(); } else { toast(j.error||j.output||"Could not restart it."); b.disabled=false; b.innerHTML="Restart"+ic("redo"); }
  }).catch(function(){ toast("The page could not reach the hub."); b.disabled=false; b.innerHTML="Restart"+ic("redo"); });
});
function cancelXbtn(r,label){
  if(jstopping(r.j||r)) return stoppingBtn("xbtn x2");
  var on=armed.id===String(r.id)&&Date.now()<armed.until;
  return '<button class="xbtn danger'+(on?" confirm":"")+'" type="button" data-cancel="'+r.id+'" data-label="'+esc(label)+'">'+(on?confirmText(label):esc(label)+ic("stop"))+'</button>';
}
function jactions(r){
  var L=jlinks(r), a=[], logb='<button class="xbtn x2" type="button" data-log="'+r.id+'" data-name="'+esc(r.name)+'" title="Open the whole log">Full log'+ic("ext")+'</button>';
  var runAttr=r.run&&r.run.run_id?' data-run="'+esc(r.run.run_id)+'"':'';
  var rayb=L.ray?'<a class="xbtn x2" href="'+esc(L.ray)+'" target="_blank" rel="noopener" title="Open the Ray Dashboard of this job">Ray'+ic("ext")+'</a>':'';   /* the job's Ray Dashboard, while its Ray head is up */
  if(r.st==="serving"){ if(r.j.share) a.push(shareLink("xbtn")); else if(r.j.serve&&r.j.serve.ready) a.push('<a class="xbtn" href="#/inference" data-chat="'+r.id+'">Open chat'+ic("chat")+'</a>'); else a.push(logb); a.push(cancelXbtn(r,"Stop endpoint")); }
  else if(r.st==="running"){ a.push(L.mlflow?'<a class="xbtn x2" href="'+esc(L.mlflow)+'" target="_blank" rel="noopener" title="Open this run in MLflow">MLflow'+ic("ext")+'</a>':logb); if(L.ray) a.push(rayb); a.push(cancelXbtn(r,"Cancel job")); }
  else if(r.st==="queued"){ a.push(logb); a.push(cancelXbtn(r,"Cancel")); }
  else if((r.st==="failed"||r.st==="cancelled")&&r.k==="train"){ if(canResume(r)) a.push('<button class="xbtn" type="button" data-start="resume"'+runAttr+'>Resume'+ic("redo")+'</button>'); a.push(restartXbtn(r,!canResume(r))); a.push(logb); }
  else if(r.st==="completed"&&r.k==="train"&&r.run){ a.push('<button class="xbtn" type="button" data-start="register"'+runAttr+'>Register model'+ic("arrow")+'</button>'); a.push(restartXbtn(r,false)); a.push(L.mlflow?'<a class="xbtn x2" href="'+esc(L.mlflow)+'" target="_blank" rel="noopener" title="Open this run in MLflow">MLflow'+ic("ext")+'</a>':logb); }
  else if(/failed|cancelled|completed/.test(r.st)&&(r.k==="serve"||r.k==="eval")){ a.push(restartXbtn(r,true)); a.push(logb); }
  else a.push(logb);
  return a.join("");
}
/* What bhaskera-diagnose says about a job, and the command it was started with: asked once per job when its panel opens. */
JS.diag={};
function jdiag(r){ var key=r.id+":"+r.st, d=JS.diag[key]; if(d) return d;
  JS.diag[key]=d={loading:true};
  api("api/diagnose?job="+r.id+(r.st==="failed"?"":"&log=0"),{headers:{"X-Requested-With":"bhaskera"}}).then(function(x){
    JS.diag[key]=x.j||{}; if(JS.sel===r.id) drawPanel(true); }).catch(function(){ JS.diag[key]={}; });
  return d; }
function evLine(n,text){ return '<div class="evl"><button type="button" class="linkbtn mono" data-around="'+n+'" title="Show the log around this line">log line '+n+'</button><code>'+esc(text||"")+'</code></div><div class="evx" hidden></div>'; }
function jevidence(r){ var d=jdiag(r); if(d.loading) return '<div class="muted evwait">Reading the log …</div>';
  if(d.error||!d.end) return "";
  var h="", e=d.end;
  if(e.state==="cancelled"||e.state==="node-check"){ h+='<p>'+esc(e.text)+'</p>'; if(e.line_no) h+=evLine(e.line_no,e.evidence); (e.problems||[]).forEach(function(p){ h+=evLine(p[0],p[1]); }); }
  (d.findings||[]).forEach(function(f){ h+='<div class="evf"><b>'+esc(f.title.charAt(0).toUpperCase()+f.title.slice(1))+(f.host?' on <span class="mono">'+esc(f.host)+'</span>':'')+'</b><p>'+esc(f.hint)+'</p>'+(f.line_no?evLine(f.line_no,f.evidence):'')+'</div>'; });
  if(d.first_error) h+='<p>No known cause matched. The first error in the log:</p>'+evLine(d.first_error.line_no,d.first_error.text);
  return h?'<div class="evid"><h4>What the log shows<span class="muted"> · the same as <code>bhaskera-diagnose</code></span></h4>'+h+'</div>':""; }
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("[data-around]"); if(!b) return;
  var x=b.parentNode.nextElementSibling; if(!x) return;
  if(!x.hidden){ x.hidden=true; return; }
  var n=Number(b.getAttribute("data-around")); x.hidden=false; x.innerHTML='<span class="muted">Reading …</span>';
  api("api/log?job="+JS.sel+"&around="+n,{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){ var j=r.j||{};
    if(j.error){ x.textContent=j.error; return; }
    x.innerHTML='<pre class="logx">'+(j.rows||[]).map(function(row){ return '<span'+(row[0]===n?' class="hit"':'')+'><i>'+row[0]+'</i>'+esc(row[1])+'</span>'; }).join("")+'</pre>'; }); });
function jreason(r){
  var j=r.j;
  if(r.st==="queued") return '<div class="reason neutral">Waiting because '+esc(j.reason?waitText(j.reason):"no nodes are free yet")+'.'+(j.start_est&&!isNaN(Date.parse(j.start_est))?' Slurm expects it to start about '+when(Date.parse(j.start_est))+'.':'')+'</div>';
  if(r.st==="failed"){ var why=(j.reason||[]); return (r.fixed?'<div class="reason" style="border-color:var(--okc,#24a148)"><b style="font-weight:600">Resolved</b> Run again as <button type="button" class="linkbtn" data-jopen="'+r.fixed.id+'">#'+r.fixed.id+'</button>, which '+(r.fixed.st==="completed"?"completed":"is "+r.fixed.st)+'.</div>':'')+'<div class="reason"><b style="font-weight:600">'+esc(FAIL_LABEL[j.state]||"The job stopped with an error")+'</b>'+(why.length?'<ul>'+why.map(function(x){ var w=plainWhy(x); return '<li>'+esc(w.charAt(0).toUpperCase()+w.slice(1))+'</li>'}).join("")+'</ul>':'')+'</div>'+jevidence(r); }
  if(r.st==="cancelled") return '<div class="reason neutral">Cancelled before it finished.</div>';
  if(r.st==="completed"&&j.state==="TIMEOUT") return '<div class="reason neutral">The endpoint ran until its time limit, which is how endpoints end. Start it again from Serve to chat more.</div>';
  return "";
}
function jbody(r){ return JS.ptab==="Nodes"?jnodes(r):JS.ptab==="Logs"?jlogs(r):JS.ptab==="Metrics"?jmetrics(r):JS.ptab==="Timeline"?jtimeline(r):jsummary(r); }
/* What happened, and when: Slurm's times (submitted, started, ended) and the stages the job and its trainer recorded. */
JS.tl={};
function tlEvents(r){ var c=JS.tl[r.id], live=/running|queued|serving/.test(r.st);
  if(!c||(!c.loading&&live&&Date.now()-c.at>20000)){ var keep=c&&c.ev; JS.tl[r.id]=c={loading:!keep,at:Date.now(),ev:keep||[]};
    api("api/timeline?job="+r.id,{headers:{"X-Requested-With":"bhaskera"}}).then(function(x){ JS.tl[r.id]={at:Date.now(),ev:(x.j&&x.j.events)||[]}; if(JS.sel===r.id&&JS.ptab==="Timeline") drawPanel(true); })
      .catch(function(){ JS.tl[r.id]={at:Date.now(),ev:[]}; }); }
  return c; }
var TL_NAME={"node-check":"Node check started","node-check-ok":"Node check passed","node-check-failed":"Node check found a problem","ray":"Ray starting on the nodes",
  "first-step":"First training step done","eval":"Evaluation","checkpoint":"Checkpoint saved","finished":"Training finished","ended":"Job script finished","restarted":"Restarted"};
var TL_PHASE={"distributed init":"connecting the GPUs","build_model":"loading the model","wrap_model":"preparing the model for the GPUs","resume checkpoint":"looking for a checkpoint to resume","first batch + first step":"running the first step"};
function tlTime(v){ if(!v) return null; var t=typeof v==="number"?v*1000:Date.parse(v); return isNaN(t)?null:t; }
function jtimeline(r){
  var j=r.j, c=tlEvents(r), now=Date.now(), rows=[];
  var sub=tlTime(j.submitted), start=tlTime(j.started)||(r.st==="running"&&r.secs!=null?now-r.secs*1000:(r.end&&r.secs?r.end-r.secs*1000:null)), end=r.end||null;
  if(sub) rows.push({t:sub,k:"slurm",name:"Submitted",d:"waiting in the "+(r.part||"")+" queue"});
  if(start) rows.push({t:start,k:"slurm",name:"Nodes given",d:(r.nodes?r.nodes+(r.nodes===1?" node":" nodes"):"")+((j.nodes||[]).length?": "+j.nodes.map(function(n){return n.host||n}).join(", "):"")});
  (c.ev||[]).forEach(function(e){ if(e.event==="started") return;
    rows.push({t:e.t*1000,k:e.event,name:e.event==="phase"?"Start-up: "+(TL_PHASE[e.detail]||e.detail):(TL_NAME[e.event]||e.event),d:e.event==="phase"?"":e.detail}); });
  if(end) rows.push({t:end,k:"slurm",name:"Ended",d:(j.state||"")+(j.exit_code?" · exit code "+String(j.exit_code).split(":")[0]:"")});
  else if(r.st==="queued") rows.push({t:now,k:"now",name:"Now",d:"still waiting"+(j.start_est&&tlTime(j.start_est)?"; Slurm expects it to start at "+when(tlTime(j.start_est)):"")});
  else rows.push({t:now,k:"now",name:"Now",d:"still running"});
  rows.sort(function(a,b){ return a.t-b.t; });
  /* where the time went: queue, setting up, training, wrap-up */
  var first=(c.ev||[]).filter(function(e){return e.event==="first-step"})[0], fin=(c.ev||[]).filter(function(e){return e.event==="finished"||e.event==="ended"})[0];
  var t1=first?first.t*1000:null, t2=fin?fin.t*1000:null, last=end||now, parts=[];
  if(sub&&start) parts.push(["Queue",start-sub,"q"]);
  if(start&&t1) parts.push(["Setting up",t1-start,"s"]);
  if(t1) parts.push(["Training",(t2||last)-t1,"t"]);
  if(t2&&end&&end>t2) parts.push(["Wrap-up",end-t2,"w"]);
  if(start&&!t1) parts.push([r.st==="running"?"Running":"Ran",last-start,"t"]);
  var total=parts.reduce(function(a,p){return a+Math.max(0,p[1])},0);
  var bar=total>0?'<div class="tlbar" role="img" aria-label="'+esc(parts.map(function(p){return p[0]+" "+dur(p[1]/1000)}).join(", "))+'">'+parts.map(function(p){ var w=Math.max(0,p[1])/total*100; return '<i class="tl'+p[2]+'" style="width:'+w.toFixed(2)+'%" title="'+esc(p[0]+": "+dur(p[1]/1000))+'"></i>'; }).join("")+'</div><div class="tllegend">'+parts.map(function(p){ return '<span><i class="tl'+p[2]+'"></i>'+esc(p[0])+' <b>'+dur(Math.max(0,p[1])/1000)+'</b></span>'; }).join("")+'</div>':"";
  var gaps=rows.map(function(x,i){ return i<rows.length-1?rows[i+1].t-x.t:0; }), big=gaps.indexOf(Math.max.apply(null,gaps));
  var list='<ol class="tl">'+rows.map(function(x,i){ var g=gaps[i];
    return '<li class="'+(x.k==="node-check-failed"?"bad":x.k==="now"?"now":"")+(i===big&&g>60000&&rows.length>2?" long":"")+'"><span class="tltime mono">'+esc(new Date(x.t).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false}))+'</span><div><b>'+esc(x.name)+'</b>'+(x.d?'<span class="muted"> '+esc(x.d)+'</span>':'')+
      (i<rows.length-1&&g>=1000?'<span class="tlg">'+dur(g/1000)+(i===big&&g>60000&&rows.length>2?' · the longest stage':'')+'</span>':'')+'</div></li>'; }).join("")+'</ol>';
  var note=c.loading?'<p class="muted">Reading the timeline …</p>':(!(c.ev||[]).length&&(j.kind||r.k)==="train"&&r.st!=="queued"?'<p class="muted tlnote">Only Slurm\'s times are known for this job. Training jobs started from now on also record each stage inside the job: the node check, Ray, model loading, the first step, every evaluation and checkpoint.</p>':'');
  return '<div class="blk"><h3>Where the time went</h3>'+(bar||'<p class="muted">Not started yet.</p>')+'</div><div class="blk"><h3>What happened</h3>'+list+note+'</div>';
}
function drawPanel(refresh){
  var r=JS.sel!=null?jrow(JS.sel):null; document.body.classList.toggle("open",!!r); if(!r){ stopPanelLog(); return; }
  var tabs=jtabs(r); if(tabs.indexOf(JS.ptab)<0) JS.ptab="Summary";
  if(refresh&&$("#panel .pbody")&&$("#panel").getAttribute("data-for")===String(r.id)){
    if(JS.ptab!=="Logs"&&JS.ptab!=="Metrics"){ var pb=$("#panel .pbody"), top=pb.scrollTop; pb.innerHTML=jbody(r); pb.scrollTop=top; }
    $("#panel .pfoot").innerHTML=jactions(r); $("#panel .phd .st").outerHTML=jTag(r);
    var rs=jreason(r), rb=$("#panel .prsn"); if(rb&&rb._h!==rs){ rb.innerHTML=rs; rb._h=rs; }     /* only when it changed: an open log excerpt stays open */
    return;
  }
  $("#panel").setAttribute("data-for",r.id);
  $("#panel").innerHTML='<div class="phd"><div class="w"><small>'+esc(r.kind)+' · #'+r.id+'</small><h2>'+esc(r.name)+'</h2>'+jTag(r)+(flCanDraw(r)?'<button type="button" class="flbtn" data-flow="'+r.id+'">'+ic("flow")+'How it runs</button>':'')+'</div><button class="ibtn" id="pclose" type="button" aria-label="Close details">'+ic("close")+'</button></div>'+
    '<div class="prsn">'+jreason(r)+'</div><div class="ptabs" role="tablist">'+tabs.map(function(t){return '<button role="tab" type="button" data-p="'+t+'" class="'+(t===JS.ptab?"on":"")+'" aria-selected="'+(t===JS.ptab)+'">'+t+'</button>'}).join("")+'</div>'+
    '<div class="pbody">'+jbody(r)+'</div><div class="pfoot">'+jactions(r)+'</div>';
  cink($("#panel .ptabs")); panelLogTimer(); $("#panel .prsn")._h=jreason(r);
}
/* "How it runs": a job drawn from its own settings (api/flow). Training, data preparation, a benchmark or a chat server. */
var FL={job:null,data:{},back:null};
function flN(n){ n=Number(n); return isFinite(n)?n.toLocaleString("en-US"):String(n); }
function flLr(x){ x=Number(x); if(!isFinite(x)) return String(x); if(x===0) return "0"; var e=Math.floor(Math.log10(Math.abs(x))), m=x/Math.pow(10,e); return (Math.round(m*10)/10)+"e"+e; }
function flT(x,y,s,c,a){ return '<text x="'+x+'" y="'+y+'"'+(c?' class="'+c+'"':'')+(a?' text-anchor="'+a+'"':'')+'>'+esc(String(s))+'</text>'; }
function flR(x,y,w,h,c,ex){ return '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" class="'+c+'"'+(ex||'')+'/>'; }
function flA(d,blue){ return '<path d="'+d+'" class="'+(blue?"fa2":"fa")+'" marker-end="url(#'+(blue?"flab":"fla")+')"/>'; }
function flCut(s,n){ s=String(s||""); return s.length>n?s.slice(0,n-1)+"…":s; }
var FL_DEFS='<defs><marker id="fla" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="fmk"/></marker>'+
  '<marker id="flab" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="fmk2"/></marker>'+
  '<marker id="flring" viewBox="0 0 10 10" refX="5" refY="5" markerUnits="userSpaceOnUse" markerWidth="22" markerHeight="22" orient="auto"><path d="M0 0L10 5L0 10z" class="fmk2"/></marker><pattern id="flhat" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" class="fhb"/><line x1="0" y1="0" x2="0" y2="5" class="fhl"/></pattern></defs>';
function flSvg(h,body,label){ return '<svg class="fl" viewBox="0 0 1400 '+h+'" role="img" aria-label="'+esc(label)+'">'+FL_DEFS+body+'</svg>'; }
function flModelName(m){ return (m&&m.name)||"the model"; }
function flIsMoe(m){ return !!(m&&m.experts>1); }

/* ---------- training ---------- */
function flTrain(d,r){
  var m=d.model||{}, me=d.method||{}, da=d.data||{}, t=d.train||{}, di=d.dist||{}, ck=d.ckpt||{}, moe=flIsMoe(m);
  var N=Math.max(1,r.nodes||1), G=Math.max(1,GPN||1), W=N*G, lora=me.lora, s="";
  s+=flT(30,22,"How a step runs","k");
  /* data */
  s+='<g transform="translate(30,90)"><ellipse cx="45" cy="70" rx="40" ry="10" class="ftl"/>'+flR(5,40,80,30,"ftl0")+'<line x1="5" y1="40" x2="5" y2="70" class="ftll"/><line x1="85" y1="40" x2="85" y2="70" class="ftll"/><ellipse cx="45" cy="40" rx="40" ry="10" class="ftl"/><ellipse cx="45" cy="16" rx="40" ry="10" class="ftl2"/>'+
    flT(45,100,flCut(da.name||"training data",18),"t","middle")+flT(45,116,"tokenised · "+flN(da.seq_len)+(da.packing?", packed":""),"s","middle");
  if(da.val) s+=flR(0,126,72,8,"fteal")+flR(74,126,16,8,"fgrn")+flT(45,148,"train · validation","m","middle");
  else s+=flR(0,126,90,8,"fteal")+flT(0,148,"train only","m");
  if((da.modalities||[]).some(function(x){return x!=="text"})) s+=flT(45,166,"with "+da.modalities.filter(function(x){return x!=="text"}).join(", "),"s","middle");
  s+='</g>'+flA("M125 145 H170");
  s+='<g transform="translate(176,116)">'+flR(0,0,84,58,"fbx")+flT(42,20,"Ray Data","t","middle")+flT(42,36,flN(t.batch)+" row"+(t.batch==1?"":"s")+" per GPU","s","middle")+(t.grad_accum>1?flT(42,50,"× "+t.grad_accum+" before a step","s","middle"):"")+'</g>';
  /* the GPUs: what each one holds */
  var st=di.strategy||"fsdp", frac=1, idx=function(){ return 0; }, cap;
  if(me.qlora||st==="ddp"){ cap="A full copy of the model on each of the "+W+" GPU"+(W>1?"s":"")+" (DDP)"+(me.qlora?", in 4 bits (QLoRA)":""); }
  else if(st==="hsdp"){ var S=di.hsdp_shard||G; frac=1/S; idx=function(g){ return g%S; }; cap="Weights split in "+S+" inside each group, copied across groups (HSDP)"; }
  else if(st==="pipeline"){ var P=di.stages||4; frac=1/P; idx=function(g){ return g%P; }; cap="Layers split over "+P+" GPUs (pipeline, "+di.microbatches+" micro-batches)"; }
  else { frac=1/W; idx=function(g){ return g; }; cap="Weights split in "+W+" (FSDP)"; }
  var efrac=frac, eidx=idx;
  if(moe&&di.ep>1){ efrac=1/di.ep; eidx=function(g){ return g%di.ep; }; cap+=" · experts split in "+di.ep+" (expert parallel)"; }
  if(di.cp>1) cap+=" · each sequence split over "+di.cp+" GPUs (context parallel)";
  if(di.cpu_offload) cap+=" · weights kept in CPU memory";
  var nodes=N>1?[0,N-1]:[0], gpus=G>1?[0,G-1]:[0], gh=52, nh=16+gpus.length*gh, y0=34+(N>1?0:(124-nh)/2|0);
  var bar=function(x,y,f,k,cl,bg){ var w=96, pw=Math.max(3,w*f), px=x+Math.min(w-pw,w*f*k); return flR(x,y,w,24,bg)+flR(px.toFixed(1),y,pw.toFixed(1),24,cl); };
  s+=flT(490,22,flCut(cap,92),"s","middle");
  nodes.forEach(function(n,ni){ var ny=y0+ni*(nh+10);
    s+=flR(322,ny,336,nh,"fgr")+flT(330,ny+13,"node "+(n+1)+(N>2&&ni===1?"  ·  "+(N-2)+" more like it in between":""),"m");
    gpus.forEach(function(gi,gj){ var g=n*G+gi, gy=ny+16+gj*gh;
      s+='<g transform="translate(334,'+gy+')">'+flR(0,0,312,42,"fbx")+flT(8,25,"GPU "+gi,"m");
      s+=bar(56,9,frac,idx(g),lora?"fpd":"facc",lora?"fpu":"facs");
      if(moe) s+=bar(162,9,efrac,eidx(g),lora&&!me.experts?"fpe":"facc",lora&&!me.experts?"fpl":"facs");
      if(lora) s+=flR(272,9,12,24,"facc");
      s+='</g>'; }); });
  var ly=y0+nodes.length*(nh+10)+6;
  s+='<g transform="translate(334,'+ly+')">'+flR(0,0,12,10,lora?"fpd":"facc")+flT(18,9,lora?"weights (frozen)":"weights (trained)","s")+
    (moe?flR(150,0,12,10,lora&&!me.experts?"fpe":"facc")+flT(168,9,"experts"+(lora&&!me.experts?" (frozen)":""),"s"):"")+
    (lora?flR(260,0,12,10,"facc")+flT(278,9,"LoRA r"+me.r,"s"):"")+'</g>';
  var fy=145, cnt=W>1?nodes.length*gpus.length:1;
  for(var i=0;i<cnt;i++){ var ty=y0+(i>=gpus.length?nh+10:0)+16+(i%gpus.length)*gh+21; s+='<path d="M260 '+fy+' C292 '+fy+' 290 '+ty+' 330 '+ty+'" class="fteals" marker-end="url(#fla)"/>'; }
  s+=flA("M664 150 H714",true);
  /* the step loop */
  var steps=Number(t.steps)||1, wf=Math.min(1,Math.max(0,(Number(t.warmup)||0)/steps)), pts=[];
  for(var k=0;k<=24;k++){ var u=k/24, v=u<wf?u/wf:(wf>=1?1:0.5*(1+Math.cos(Math.PI*(u-wf)/(1-wf)))); pts.push((-44+88*u).toFixed(1)+","+(26-46*v).toFixed(1)); }
  s+='<g transform="translate(905,150)"><circle r="80" class="fring0"/>'+
    '<path d="M0 -80 A80 80 0 0 1 80 0" class="fring" marker-end="url(#flring)"/><path d="M80 0 A80 80 0 0 1 0 80" class="fring"/><path d="M0 80 A80 80 0 0 1 -80 0" class="fring"/><path d="M-80 0 A80 80 0 0 1 0 -80" class="fring"/>'+
    '<polyline points="'+pts.join(" ")+'" class="fcurve"/><line x1="-46" y1="28" x2="48" y2="28" class="fln2"/>'+
    flT(0,-32,"lr "+flLr(t.lr),"m","middle")+flT(0,44,(t.warmup?"warm-up "+flN(t.warmup)+", ":"")+"cosine","s","middle")+flT(0,58,flN(t.steps)+" steps","m","middle")+
    flR(-50,-128,100,26,"facc")+flT(0,-110,"1 Forward","t w","middle")+
    flR(96,-13,70,26,"fbx")+flT(131,5,"2 Loss","t","middle")+
    flR(-50,100,100,26,"fbx")+flT(0,118,"3 Backward","t","middle")+
    flR(-180,-13,82,26,"fbx")+flT(-139,5,"4 Update","t","middle")+
    flT(0,-136,(d.dtype==="bfloat16"?"bf16":d.dtype)+(di.act_ckpt?" · activation checkpointing":""),"s","middle")+
    flT(131,30,"cross-entropy on","s","middle")+flT(131,44,da.loss_on==="all"?"every token":"answer tokens","s","middle")+(moe?flT(131,58,"+ balance × "+((d.moe||{}).aux),"m","middle"):"")+
    flT(0,142,(lora?"gradients for LoRA only":"gradients for every weight")+" · clip "+t.clip,"s","middle")+
    flT(-139,30,"AdamW","m","middle")+flT(-139,44,"decay "+t.weight_decay,"m","middle")+'</g>';
  /* what it writes */
  var ev=t.eval_steps>0&&da.val;
  s+='<g transform="translate(1110,30)">'+(ev?flR(0,0,260,74,"fgrs"):flR(0,0,260,74,"fbx",' stroke-dasharray="4 3"'))+
    '<g transform="translate(12,14)">'+flR(0,0,40,46,"fbx")+'<path d="M8 34 L16 24 L24 28 L32 14" class="fgline"/></g>'+
    (ev?flT(62,26,"Evaluate every "+flN(t.eval_steps)+" steps","t")+flT(62,44,"on the validation split","s")+flT(62,60,t.target_eval_loss!=null?"stops early at eval loss "+t.target_eval_loss:"loss · accuracy · perplexity","m")
       :flT(62,30,"No evaluation while training","t")+flT(62,48,da.val?"eval_steps is 0":"no validation split","s"))+'</g>';
  s+='<g transform="translate(1110,118)">'+(ck.on?flR(0,0,260,62,"fbx"):flR(0,0,260,62,"fbx",' stroke-dasharray="4 3"'))+'<g transform="translate(14,13)">'+flR(0,0,30,36,"facs")+flR(6,0,18,12,"fbx")+'</g>'+
    (ck.on?flT(56,28,"Checkpoint every "+flN(ck.every)+" steps","t")+flT(56,46,"newest "+ck.keep+" kept · resumable","m"):flT(56,28,"No checkpoints","t")+flT(56,46,"a stopped run starts over","m"))+'</g>';
  s+='<g transform="translate(1110,194)">'+flR(0,0,260,62,"fbx")+flR(16,16,12,30,"facc")+flR(30,16,12,30,lora?"facs":"facc")+
    (lora?flT(56,28,"At the end: adapter","t")+flT(56,46,"PEFT format"+((d.log||{}).adapter?" → MLflow":""),"m"):flT(56,28,"At the end: full weights","t")+flT(56,46,"in the checkpoint folder","m"))+'</g>';
  s+='<g transform="translate(1110,270)">'+flR(0,0,260,46,"fbx",' stroke-dasharray="4 3"')+flT(14,20,"Then: chat, benchmark, register","t")+flT(14,36,"from this job's panel","m")+'</g>';
  s+='<g class="fa"><path d="M962 92 C1030 70 1060 67 1104 67" marker-end="url(#fla)"/><path d="M1072 150 H1104" marker-end="url(#fla)"/><path d="M962 208 C1030 222 1060 225 1104 225" marker-end="url(#fla)"/></g>';
  var bottom=Math.max(340,ly+30);
  var inside=flModel(m,me,bottom);
  return flSvg(bottom+inside.h,s+inside.s,"How a training step of this job runs, and the layers of "+flModelName(m));
}
/* the inside of the model, from its config.json */
function flModel(m,me,y){
  var s='<line x1="30" y1="'+(y+6)+'" x2="1370" y2="'+(y+6)+'" class="fln2"/>';
  if(!m.layers){ return {s:s+flT(30,y+34,"Inside the model","k")+flT(30,y+58,"The layers are drawn from the model's config.json, which is not readable from here.","s"),h:76}; }
  var moe=flIsMoe(m), lora=me&&me.lora, tg=(me&&me.targets)||["auto"], all=tg.indexOf("auto")>=0||tg.indexOf("all-linear")>=0;
  var onAttn=lora&&(all||tg.some(function(x){return /q_proj|k_proj|v_proj|o_proj|qkv|attn/.test(x)})), onMlp=lora&&(all||tg.some(function(x){return /gate|up_proj|down_proj|mlp|fc/.test(x)}));
  var Y=y+48; s+=flT(30,y+32,"Inside the model · "+flModelName(m)+(m.type?" ("+m.type+")":""),"k");
  var x=30;
  if(m.multimodal){ s+='<g transform="translate('+x+','+(Y+10)+')">'+flR(0,0,96,52,"ftl0b")+flT(48,22,(m.encoders||["media"]).join(" + ")+" encoder","t","middle")+flT(48,40,(me&&(me.encoders||[]).length)?"with LoRA":"frozen","m","middle")+'</g>'; s+=flA("M"+(x+98)+" "+(Y+36)+" H"+(x+120)); x+=124; }
  s+='<g transform="translate('+x+','+Y+')" class="mono10">'+flR(0,0,34,20,"fgr0")+flT(17,14,"872","","middle")+flR(0,24,34,20,"facs")+flT(17,38,"5264","","middle")+flR(0,48,34,20,"facs")+flT(17,62,"…","","middle")+flT(17,88,"tokens","s","middle")+'</g>';
  s+=flA("M"+(x+40)+" "+(Y+34)+" H"+(x+66)); x+=70;
  s+='<g transform="translate('+x+','+Y+')">'+flR(0,0,86,68,"fpu")+flT(43,30,"Embed","t","middle")+flT(43,48,m.hidden?flN(m.hidden)+" wide":"","m","middle")+'</g>';
  s+=flA("M"+(x+90)+" "+(Y+34)+" H"+(x+114)); x+=118;
  var bw=1122-x+(m.multimodal?0:0), end=1370-226, bx=x; bw=end-bx-30;
  s+='<g transform="translate('+bx+','+(Y-12)+')">'+flR(0,0,bw,104,"fgr",' stroke-dasharray="4 3"')+flT(bw-8,16,"× "+m.layers+" layers","m","end");
  var gq=m.kv_heads&&m.heads&&m.kv_heads<m.heads;
  s+='<g transform="translate(14,22)">'+flR(0,0,190,68,"fpu")+flT(10,20,"Attention","t")+flT(10,38,gq?"grouped-query":"multi-head","m")+flT(10,54,(m.heads?m.heads+" query"+(m.kv_heads?" / "+m.kv_heads+" KV":""):"")+" · RoPE","m")+(onAttn?flR(164,10,16,48,"facc"):"")+'</g>';
  s+=flA("M208 56 H236");
  if(moe){
    s+='<g transform="translate(240,22)"><path d="M34 0 L68 34 L34 68 L0 34Z" class="fpbx"/>'+flT(34,38,"Router","t","middle")+'</g>'+flT(274,100,me&&me.freeze_router?"frozen":"","s","middle");
    s+='<g class="fpa"><path d="M308 56 C330 56 330 32 350 32"/><path d="M308 56 C330 56 330 48 350 48"/><path d="M308 56 C330 56 330 64 350 64"/><path d="M308 56 C330 56 330 80 350 80"/></g>';
    var E=Math.min(m.experts,128), cols=16, rows=Math.ceil(E/cols), cw=13, chh=Math.min(8,Math.floor(58/rows)), pick={}, seed=7;
    for(var p=0;p<Math.min(m.top_k,E);p++){ seed=(seed*37+11)%E; while(pick[seed]) seed=(seed+1)%E; pick[seed]=1; }
    s+='<g transform="translate(354,22)">'+flR(0,0,cols*cw+8,68,"fpl")+'<g transform="translate(4,'+((68-rows*(chh+1))/2|0)+')">';
    for(var e=0;e<E;e++) s+=flR((e%cols)*cw,Math.floor(e/cols)*(chh+1),cw-2,chh,pick[e]?"fpd":"fbx");
    s+='</g>'+(me&&me.lora&&me.experts?flR(cols*cw+10,4,8,60,"facc"):"")+'</g>';
    var tx=354+cols*cw+28;
    s+=flT(tx,40,flN(m.experts)+" experts"+(m.experts>128?" (128 drawn)":""),"m")+flT(tx,56,m.top_k+" used per token","m")+(m.shared_experts?flT(tx,72,"+ "+m.shared_experts+" shared","m"):"");
    s+=flA("M"+(tx+118)+" 56 H"+(tx+142));
    s+='<g transform="translate('+(tx+146)+',22)"><circle cx="34" cy="34" r="30" class="fpbx"/>'+flT(34,32,"weighted","t","middle")+flT(34,46,"sum","t","middle")+'</g>';
  } else {
    s+='<g transform="translate(240,22)">'+flR(0,0,200,68,"fpu")+flT(10,20,"Feed-forward","t")+flT(10,38,"dense","m")+flT(10,54,m.ffn?flN(m.ffn)+" wide":"","m")+(onMlp?flR(174,10,16,48,"facc"):"")+'</g>';
  }
  s+='</g>';
  var hx=bx+bw+4;
  s+=flA("M"+hx+" "+(Y+34)+" H"+(hx+24));
  s+='<g transform="translate('+(hx+28)+','+Y+')">'+flR(0,0,100,68,"fpu")+flT(50,30,"LM head","t","middle")+flT(50,48,m.vocab?flN(m.vocab)+" scores":"","m","middle")+'</g>';
  s+=flA("M"+(hx+132)+" "+(Y+34)+" H"+(hx+156));
  s+='<g transform="translate('+(hx+160)+','+(Y+8)+')">'+flR(0,0,60,52,"fbx")+flT(30,24,"Next","t","middle")+flT(30,40,"token","t","middle")+'</g>';
  s+=flT(30,Y+122,(lora?"Blue marks where LoRA adapters sit. ":"")+(moe?"Each token goes through "+m.top_k+" of "+flN(m.experts)+" experts in every layer.":"A dense model: every layer runs in full for every token."),"s");
  return {s:s,h:Y+140-y};
}

/* ---------- data preparation ---------- */
var FL_TPL={chatml:["<|im_start|>user","<|im_start|>assistant"],sharegpt:["human:","gpt:"],alpaca:["### Instruction:","### Response:"],dolly:["### Instruction:","### Response:"],
  prompt_completion:["prompt:","completion:"],qa:["question:","answer:"],plaintext:["text",""],reasoning:["<|im_start|>user","<think> … </think> answer"],tool_calling:["user + tools","tool call / answer"],scored_response:["prompt","response + score"]};
function flTok(d,r){
  var da=d.data||{}, m=d.model||{}, tp=FL_TPL[da.format]||FL_TPL.chatml, plain=da.format==="plaintext", s="";
  s+='<g transform="translate(40,40)"><path d="M16 0 H70 L80 10 V80 H16Z" class="fbx"/><path d="M8 8 H62 L72 18 V88 H8Z" class="fbx"/><path d="M0 16 H54 L64 26 V96 H0Z" class="fbx"/>';
  for(var i=0;i<4;i++) s+='<line x1="10" x2="54" y1="'+(42+i*12)+'" y2="'+(42+i*12)+'" class="fln2"/>';
  s+=flT(36,122,"Your rows","t","middle")+flT(36,138,flCut(da.train||"JSON lines",22),"s","middle")+flT(36,154,da.format||"","m","middle")+'</g>';
  s+=flA("M140 90 H200");
  s+='<g transform="translate(210,40)">'+flR(0,0,200,40,"fgr")+flT(8,16,tp[0],"m")+flT(8,32,"How do I reset my…","s")+(plain?"":flR(0,50,200,40,"facs0")+flT(8,66,tp[1],"m")+flT(8,82,"Open Settings, then…","s"))+
    flT(100,118,plain?"Plain text":"Chat template","t","middle")+flT(100,134,plain?"rows used as they are":"the model's own format","s","middle")+'</g>';
  s+=flA("M420 90 H470",true);
  s+='<g transform="translate(480,58)" class="mono10">';
  [["151644","872","4340","653"],["151644","77091","5264","…"]].forEach(function(row,ri){ row.forEach(function(v,ci){ s+=flR(ci*44,ri*30,40,22,ri?"facs":"fgr0")+flT(ci*44+20,ri*30+15,v,"","middle"); }); });
  s+='</g>'+flT(566,140,"Tokenise","t","middle")+flT(566,156,flModelName(m)+" tokenizer","s","middle")+(m.vocab?flT(566,172,"vocabulary "+flN(m.vocab),"s","middle"):"");
  s+=flA("M664 90 H714");
  s+='<g transform="translate(724,52)">'+flT(0,-8,"one "+flN(da.seq_len)+"-token row","m");
  var segs=plain?[["facc",320]]:da.packing?[["fhat",40],["facc",64],["fhat",24],["facc",80],["fhat",30],["facc",50],["fbx",22]]:[["fhat",70],["facc",130],["fbx",130]];
  var sx=4; s+=flR(0,0,338,30,"fbx"); segs.forEach(function(g){ s+=flR(sx,4,g[1]-2,22,g[0]); sx+=g[1]; });
  if(!plain) s+=flR(0,44,10,10,"fhat")+flT(16,53,da.loss_on==="all"?"prompt: learned too":"prompt: no loss","s")+flR(130,44,10,10,"facc")+flT(146,53,"answer: learned","s");
  s+=flT(169,90,da.packing?"Mask and pack":"Mask and pad","t","middle")+flT(169,106,da.packing?"several conversations per row":"one conversation per row, padded","s","middle")+'</g>';
  s+=flA("M1072 90 H1112");
  s+='<g transform="translate(1122,40)"><ellipse cx="44" cy="84" rx="42" ry="10" class="fgr0"/>'+flR(2,10,84,74,"fgr0")+'<ellipse cx="44" cy="10" rx="42" ry="10" class="fbx"/>'+
    flT(44,118,"Write Parquet","t","middle")+flT(44,134,"input_ids, labels","s","middle")+flT(44,150,da.val?"train and validation":"train only","s","middle")+'</g>';
  s+=flA("M1214 90 H1240")+'<g transform="translate(1246,72)">'+flR(0,0,120,36,"fgrs")+flT(60,23,"Ready to train","t","middle")+'</g>';
  var note=((da.modalities||[]).some(function(x){return x!=="text"})?"Pictures, video and audio are not tokenised here: their places are marked and they are read while training. ":"")+
    "Runs on CPU with "+flN(da.workers)+" Ray workers; no GPU is used.";
  s+=flT(40,232,note,"s");
  return flSvg(248,s,"How this data preparation job turns rows into training data");
}

/* ---------- benchmark ---------- */
var FL_TASK={mmlu:["four choices, no writing","the most likely letter","choice"],arc_challenge:["four choices","the most likely answer","choice"],arc_easy:["four choices","the most likely answer","choice"],
  hellaswag:["four endings","the most likely ending","choice"],winogrande:["two options","the more likely one","choice"],truthfulqa_mc2:["several true/false answers","probability on true ones","choice"],
  gsm8k:["writes the working","final number must match","exact"],humaneval:["writes a function","hidden tests must pass","code"],mbpp:["writes a function","tests must pass","code"],ifeval:["follows instructions","each rule checked","exact"]};
function flEval(d,r){
  var s="", tasks=(d.tasks||[]).slice(), more=0; if(!tasks.length) tasks=["(the default tasks)"]; if(tasks.length>5){ more=tasks.length-5; tasks=tasks.slice(0,5); }
  var base=!d.skip_base, run=d.run, mName=d.model&&d.model.name?d.model.name:"Base model";
  s+=flT(330,24,"Tasks and how each is scored","k");
  var ly=60;
  if(base) s+='<g transform="translate(40,'+ly+')">'+flR(0,0,200,40,"fpu")+flT(12,25,flCut(run?"Base model of the run":mName,26),"t")+'</g>';
  if(run) s+='<g transform="translate(40,'+(ly+(base?56:0))+')">'+flR(0,0,200,40,"fpu")+flT(12,25,"+ "+flCut(r.run&&r.run.name||r.name||"your adapter",22),"t")+flR(172,8,14,24,"facc")+'</g>';
  s+=flT(140,ly+(base&&run?122:66),run&&base?"same questions, same seed":"","s","middle");
  var rows=tasks.length+(d.judge?1:0);
  tasks.forEach(function(tn,i){ var y=40+i*66, k=FL_TASK[tn]||FL_TASK[String(tn).split("_")[0]]||["lm-eval task","scored by its own rule","exact"];
    s+='<path d="M244 '+(ly+20)+' C290 '+(ly+20)+' 290 '+(y+30)+' 326 '+(y+30)+'" class="fa" marker-end="url(#fla)"/>';
    s+='<g transform="translate(330,'+y+')">'+flR(0,0,440,58,"fbx")+flT(12,20,flCut(tn,34)+(d.shots!=null?" · "+d.shots+"-shot":""),"t")+flT(12,38,k[0],"s")+flT(12,52,k[1],"s");
    if(k[2]==="choice") s+=flT(232,16,"A","m")+flR(246,8,60,8,"fgr0")+flT(232,30,"B","m")+flR(246,22,150,8,"facc")+flT(232,44,"C","m")+flR(246,36,40,8,"fgr0")+flT(404,30,"✓","m");
    else if(k[2]==="code") s+=flR(232,10,120,36,"fgr")+flT(240,26,"def f(x):","m")+flT(240,40,"  return …","m")+flT(362,32,"tests ✓","m");
    else s+=flR(232,10,120,36,"fgr")+flT(240,26,"… 6 × 7 =","m")+flT(240,40,"answer: 42","m")+flT(366,32,"= 42 ✓","m");
    s+='</g>'; });
  if(more) s+=flT(330,40+tasks.length*66+12,"+ "+more+" more tasks","s");
  if(d.judge){ var jy=40+tasks.length*66+(more?24:0); s+='<g transform="translate(330,'+jy+')">'+flR(0,0,440,50,"fbx",' stroke-dasharray="4 3"')+flT(12,22,"LLM judge","t")+flT(12,40,"your questions + a rubric, scored 1–10","s")+'</g>'; }
  var h=Math.max(200,40+rows*66+(more?30:0)+10);
  s+=flA("M780 "+(h/2|0)+" H820",true);
  var bars=Math.min(tasks.length,4), bw=420/bars;
  s+='<g transform="translate(830,40)">'+flR(0,0,530,h-44,"fbx")+flT(14,24,"Report in MLflow","t")+flT(14,42,"per task: "+(base&&run?"base and adapter side by side, ":"")+"with 95% intervals"+(d.samples?" and the answers kept":""),"s");
  for(var b=0;b<bars;b++){ var bx=50+b*bw, H=h-160, hh=[0.55,0.62,0.48,0.58][b]*H, ha=hh*1.12;
    if(base&&run){ s+=flR(bx,h-90-hh,26,hh,"fgr0")+flR(bx+30,h-90-ha,26,ha,"facc"); } else s+=flR(bx+14,h-90-hh,28,hh,"facc");
    s+=flT(bx+28,h-74,flCut(tasks[b],12),"m","middle"); }
  s+='<line x1="40" x2="500" y1="'+(h-90)+'" y2="'+(h-90)+'" class="fln2"/>'+flT(14,h-56,"The bars show the shape of the report. The real scores are in MLflow.","s")+'</g>';
  s+=flT(40,h-4,(d.gpus>1?d.gpus+" GPUs":"1 GPU")+(d.limit?" · "+d.limit+" questions per task":" · every question")+(d.four_bit?" · 4-bit weights":"")+(d.dtype&&d.dtype!=="bfloat16"?" · "+d.dtype:""),"s");
  return flSvg(h+8,s,"How this benchmark job scores the model");
}

/* ---------- chat server ---------- */
var FL_ENG={ray:"Ray Serve",vllm:"vLLM",transformers:"Transformers",auto:"engine picked at start"};
function flServe(d,r){
  var m=d.model||{}, moe=flIsMoe(m), tp=Math.max(1,d.tp||1), rep=Math.max(1,d.replicas||1), paged=d.engine==="vllm", s="";
  s+='<g transform="translate(40,70)"><path d="M0 0 H176 V52 H40 L24 68 L24 52 H0Z" class="fgr"/>'+flT(12,22,"How do I reset my","s")+flT(12,38,"password?","s")+flT(88,96,"Your question","t","middle")+flT(88,112,"chat window or API","s","middle")+'</g>';
  s+=flA("M232 100 H284");
  var showRep=Math.min(rep,2), showG=Math.min(tp,4), gw=Math.min(200,(420-(showG-1)*10)/showG), repH=92, bh=36+showRep*(repH+10)+(paged?70:10);
  s+='<g transform="translate(290,24)">'+flR(0,0,460,bh,"fgr")+flT(10,18,(FL_ENG[d.engine]||d.engine||"Ray Serve")+(d.nodes>1?" · "+d.nodes+" nodes":"")+(rep>1?" · "+rep+" copies":""),"m");
  for(var c=0;c<showRep;c++){ var cy=30+c*(repH+10);
    if(rep>1) s+=flT(450,cy+7,"copy "+(c===1&&rep>2?rep:c+1),"m","end");
    for(var g=0;g<showG;g++){ var gx=10+g*(gw+10), gi=(g===showG-1&&tp>showG)?tp-1:g;
      s+='<g transform="translate('+gx+','+(cy+12)+')">'+flR(0,0,gw,repH-14,"fbx")+flT(6,14,"GPU "+gi,"m");
      var f=1/tp, pw=Math.max(4,(gw-16)*f), px=8+Math.min(gw-16-pw,(gw-16)*f*gi);
      s+=flR(8,22,gw-16,26,"fpu")+flR(px.toFixed(1),22,pw.toFixed(1),26,"fpd")+(r.run||d.run?flR(8,52,gw-16,6,"facc"):"")+flT(6,72,flCut(tp>1?"1/"+tp+" of each layer":"the whole model",Math.floor(gw/6)),"s")+'</g>'; }
    if(tp>showG) s+=flT(10+(showG-1)*(gw+10)-6,cy+50,"…","t","end"); }
  if(paged){ var ky=36+showRep*(repH+10); s+=flT(10,ky+4,"KV cache, paged"+(d.max_len?" · up to "+flN(d.max_len)+" tokens per conversation":""),"m");
    for(var k=0;k<52;k++) s+=flR(10+(k%26)*17,ky+12+Math.floor(k/26)*17,14,14,k<11?"facc":k<14?"facs":"fbx"); }
  s+='</g>';
  var sumL=(tp>1?"each layer split over "+tp+" GPUs":"one GPU per copy")+(moe?" · "+m.top_k+" of "+flN(m.experts)+" experts per token":"")+(d.four_bit?" · 4-bit":"");
  s+=flT(520,bh+42,sumL,"s","middle");
  s+=flA("M756 100 H806",true);
  s+='<g transform="translate(812,60)">'+flT(0,-8,"one request over time →","m")+flR(0,0,150,44,"facc")+flT(75,20,"Prefill","t w","middle")+flT(75,36,"the whole prompt at once","s w","middle");
  for(var q=0;q<12;q++) s+=flR(158+q*16,8,12,28,q<9?"facc":"fbx");
  s+=flT(75,62,"fills the KV cache","s","middle")+flT(254,62,"Decode","t","middle")+flT(254,78,"one token per step","s","middle")+(d.cap?flT(254,94,"answers up to "+flN(d.cap)+" tokens","s","middle"):"")+
    flT(0,122,paged||d.engine==="ray"?"Other requests share every decode step (continuous batching).":"One request at a time.","s")+'</g>';
  s+=flA("M1170 100 H1212");
  s+='<g transform="translate(1218,70)"><path d="M0 0 H150 V52 H140 L124 68 L124 52 H0Z" class="facs0"/>'+flT(10,22,"Open Settings, then","s")+flT(10,38,"Security, and…","s")+flT(75,96,"Streams back","t","middle")+flT(75,112,"text appears as it is made","s","middle")+'</g>';
  if(d.run) s+='<g transform="translate(40,'+(bh-20)+')">'+flR(0,0,176,40,"fpu")+flR(150,8,14,24,"facc")+flT(10,25,flCut("+ "+(r.run&&r.run.name||"your adapter"),20),"t")+'</g>'+flT(128,bh+38,d.checkpoint?"step "+d.checkpoint+" of the run":"the final adapter","s","middle");
  return flSvg(Math.max(bh+70,220),s,"How this chat server answers a question");
}

function flHead(d,r){
  var m=d.model||{}, b=[], me=d.method||{};
  if(d.kind==="train"){ b.push(me.lora?(me.qlora?"QLoRA":"LoRA")+" r"+me.r:"Full fine-tuning"); if(m.name) b.push(m.name+(flIsMoe(m)?" (mixture of experts)":m.layers?" (dense)":""));
    var W=Math.max(1,r.nodes||1)*Math.max(1,GPN||1); b.push((r.nodes||1)+" node"+((r.nodes||1)===1?"":"s")+", "+W+" GPU"+(W===1?"":"s")); b.push(((d.dist||{}).strategy||"").toUpperCase()); }
  else if(d.kind==="tokenize"){ b.push("CPU only"); if(m.name) b.push(m.name+" tokenizer"); b.push(flN((d.data||{}).seq_len)+" tokens per row"); }
  else if(d.kind==="eval"){ b.push(d.skip_base||!d.run?"one model":"base and adapter"); if(m.name) b.push(m.name); b.push((d.tasks||[]).length+" task"+((d.tasks||[]).length===1?"":"s")); }
  else if(d.kind==="serve"){ b.push(FL_ENG[d.engine]||d.engine); if(m.name) b.push(m.name); if(d.run) b.push("with an adapter"); }
  if(d.recipe) b.push(d.recipe);
  return b.filter(Boolean);
}
var FL_TITLE={train:"Training",tokenize:"Data preparation",eval:"Benchmark",serve:"Endpoint"};
function flBody(d,r){
  if(!d) return '<p class="muted">Reading the job\'s settings …</p>';
  if(d.unknown) return '<div class="flcard"><p class="flnone">The drawing needs this job\'s settings, and '+esc(d.unknown)+'.</p></div>';
  var svg=d.kind==="train"?flTrain(d,r):d.kind==="tokenize"?flTok(d,r):d.kind==="eval"?flEval(d,r):d.kind==="serve"?flServe(d,r):"";
  return '<div class="flcard"><div class="flh"><b>'+FL_TITLE[d.kind]+'</b><span>'+esc(flHead(d,r).join(" · "))+'</span></div>'+svg+'</div>';
}
function flCanDraw(r){ return !!r&&/^(train|tokenize|eval|serve)$/.test(r.k); }
function flOpen(id){
  var r=jrow(id); if(!flCanDraw(r)) return; FL.job=id; FL.back=document.activeElement;
  document.body.classList.add("flowon"); flPaint(); $("#content").scrollTop=0;
  var bk=$("#flback"); if(bk) bk.focus();
  if(!FL.data[id]) api("api/flow?job="+id+"&kind="+r.k,{headers:{"X-Requested-With":"bhaskera"}}).then(function(x){ FL.data[id]=x.j||{kind:r.k,unknown:"the page could not read them"}; if(FL.job===id) flPaint(); })
    .catch(function(){ FL.data[id]={kind:r.k,unknown:"the page could not reach the hub"}; if(FL.job===id) flPaint(); });
}
function flPaint(){
  var r=jrow(FL.job), v=$("#flowv"); if(!v||!r) return;
  v.innerHTML='<div class="flbar"><button type="button" class="xbtn x2" id="flback">'+ic("chevl")+'Jobs</button><div><h1>How it runs</h1><p>'+esc(r.name)+' · <span class="mono">#'+r.id+'</span></p></div></div>'+flBody(FL.data[FL.job],r);
}
function flClose(){
  if(FL.job==null) return; var id=FL.job; FL.job=null; document.body.classList.remove("flowon"); var v=$("#flowv"); if(v) v.innerHTML="";
  if(JS.sel!==id) jselect(id); else drawPanel();
  setTimeout(function(){ var b=$("#panel [data-flow]"); if(b) b.focus(); },50);
}
document.addEventListener("click",function(e){ var t=e.target; if(!t||!t.closest) return;
  var b=t.closest("[data-flow]"); if(b){ flOpen(Number(b.getAttribute("data-flow"))); return; }
  if(t.closest("#flback")) flClose(); });
document.addEventListener("keydown",function(e){ if(e.key==="Escape"&&FL.job!=null&&!document.querySelector("dialog[open]")&&!popFor){ e.stopImmediatePropagation(); flClose(); } },true);
window.addEventListener("xroute",function(){ if(FL.job!=null&&routeName()!=="home"){ FL.job=null; document.body.classList.remove("flowon"); } });

/* The side menu as icons only: by the button at the top left (kept in this browser), and by itself while a details panel is open. */
(function(){ var k="exaai.rail", on=false, saved=null; try{ saved=localStorage.getItem(k); }catch(e){}
  var SMALL=1440;     /* below this width the menu starts as icons only, unless the person chose with the button */
  on=saved===null?window.innerWidth<SMALL:saved==="1";
  function set(v){ on=v; document.body.classList.toggle("rail",v); var b=$("#railbtn"); if(b){ b.setAttribute("aria-pressed",v); b.setAttribute("aria-label",v?"Show the full menu":"Show icons only in the menu"); b.title=v?"Full menu":"Icons only"; } if(saved===null&&!set.byHand) return; try{ localStorage.setItem(k,v?"1":"0"); }catch(e){} }
  set(on);
  document.addEventListener("click",function(e){ if(e.target.closest&&e.target.closest("#railbtn")){ set.byHand=true; saved=on?"0":"1"; set(!on); } });
  window.addEventListener("resize",function(){ if(saved===null&&(window.innerWidth<SMALL)!==on) set(window.innerWidth<SMALL); });
  $("#sidenav").addEventListener("pointerover",function(e){ var b=e.target.closest(".ni"), l=b&&b.querySelector(".nl"); if(!l) return;
    if($("#sidenav").offsetWidth<100) b.title=l.textContent; else if(b.title===l.textContent) b.removeAttribute("title"); });
})();
function panelLogTimer(){
  metricsTimer();
  if(JS.ptab==="Logs"&&JS.sel!=null){ if(JS.logFor!==JS.sel){ stopPanelLog(); JS.logFor=JS.sel; } loadPanelLog(); clearInterval(JS.logTimer); JS.logTimer=setInterval(loadPanelLog,5000); }
  else stopPanelLog();
}
function switchPanelTab(t){
  var r=jrow(JS.sel); if(!r) return; JS.ptab=t;
  document.querySelectorAll("#panel .ptabs button").forEach(function(b){ var on=b.getAttribute("data-p")===t; b.classList.toggle("on",on); b.setAttribute("aria-selected",on); });
  cink($("#panel .ptabs")); var pb=$("#panel .pbody"); pb.innerHTML=jbody(r); pb.scrollTop=0; panelLogTimer();
}
/* Metrics tab: hardware charts of a running training job, read from its Prometheus (no Grafana page). The user picks the charts;
   the choice is kept in this browser. */
var MX={cat:null,timer:null,mins:30,data:{}};
var MX_COLORS=["#0f62fe","#8a3ffc","#d12771","#198038","#b28600","#007d79","#fa4d56","#002d9c","#a56eff","#ee5396"];
function mxChosen(){ try{ var v=JSON.parse(localStorage.getItem("exaai.metrics")||"null"); if(Array.isArray(v)) return v; }catch(e){}
  return (MX.cat||[]).filter(function(c){return c.default}).map(function(c){return c.key}); }
function mxSave(v){ try{ localStorage.setItem("exaai.metrics",JSON.stringify(v)); }catch(e){} }
function jmetrics(r){
  if(!MX.cat){ fetch("api/metrics?list=1",{cache:"no-store"}).then(function(x){return x.json()}).then(function(d){ MX.cat=d.charts||[]; if(JS.ptab==="Metrics") switchPanelTab("Metrics"); }); return '<div class="mxwrap"><p class="muted">Loading the chart list …</p></div>'; }
  var on=mxChosen();
  var pick=MX.cat.map(function(c){ return '<label class="mxpick"><input type="checkbox" data-mx="'+c.key+'"'+(on.indexOf(c.key)>=0?" checked":"")+'> '+esc(c.title)+'</label>'; }).join("");
  var rng=[[15,"15 min"],[30,"30 min"],[60,"1 h"],[360,"6 h"]].map(function(x){ return '<option value="'+x[0]+'"'+(MX.mins===x[0]?" selected":"")+'>'+x[1]+'</option>'; }).join("");
  var charts=on.filter(function(k){ return MX.cat.some(function(c){return c.key===k}); }).map(function(k){ return '<div class="mxchart" id="mx-'+k+'">'+mxDraw(MX.data[k],k)+'</div>'; }).join("");
  return '<div class="mxwrap"><div class="mxbar"><label>Last <select id="mx-mins">'+rng+'</select></label><details class="mxmenu"><summary>Charts ('+on.length+')</summary><div class="mxlist">'+pick+'</div></details></div>'+
    (charts||'<p class="muted">No charts chosen. Add some from Charts.</p>')+'<p class="muted mxnote">From the job\'s Prometheus, every 30 s. Training loss and speed are in MLflow.</p></div>';
}
function mxDraw(d,k){
  var c=(MX.cat||[]).filter(function(x){return x.key===k})[0]||{title:k,unit:""};
  var head='<div class="mxhead"><b>'+esc(c.title)+'</b><span class="muted">'+esc(c.unit)+'</span></div>';
  if(!d) return head+'<div class="muted mxempty">Loading …</div>';
  if(d.error) return head+'<div class="muted mxempty">'+esc(d.error)+'</div>';
  var ss=(d.series||[]).filter(function(x){return x.points.length}); if(!ss.length) return head+'<div class="muted mxempty">No data yet.</div>';
  var W=600,H=110,P=3,t0=Infinity,t1=-Infinity,mx=0;
  ss.forEach(function(x){ x.points.forEach(function(p){ if(p[0]<t0)t0=p[0]; if(p[0]>t1)t1=p[0]; if(p[1]>mx)mx=p[1]; }); });
  if(c.unit==="%") mx=Math.max(mx,100); mx=mx||1; var span=Math.max(t1-t0,1);
  var nice=function(v){ return v>=100?Math.round(v):Math.round(v*10)/10; };
  var lines=ss.map(function(x,i){ var pts=x.points.map(function(p){ return ((p[0]-t0)/span*W).toFixed(1)+","+(H-P-(p[1]/mx)*(H-2*P)).toFixed(1); }).join(" ");
    return '<polyline fill="none" stroke="'+MX_COLORS[i%MX_COLORS.length]+'" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" points="'+pts+'"><title>'+esc(x.name)+'</title></polyline>'; }).join("");
  var grid=[P,H/2].map(function(y){ return '<line x1="0" x2="'+W+'" y1="'+y+'" y2="'+y+'" class="mxgrid"/>'; }).join("")+'<line x1="0" x2="'+W+'" y1="'+(H-P)+'" y2="'+(H-P)+'" class="mxaxis"/>';
  var hm=function(t){ var d=new Date(t*1000); return ("0"+d.getHours()).slice(-2)+":"+("0"+d.getMinutes()).slice(-2); };
  var last=ss.map(function(x,i){ var v=x.points[x.points.length-1][1]; return '<span class="mxkey" title="'+esc(x.name)+'"><i style="background:'+MX_COLORS[i%MX_COLORS.length]+'"></i><span class="nm">'+esc(x.name)+'</span><b>'+nice(v)+'</b></span>'; }).join("");
  return head+'<div class="mxplot"><div class="mxy" aria-hidden="true"><span>'+nice(mx)+'</span><span>'+nice(mx/2)+'</span><span>0</span></div>'+
    '<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" class="mxsvg" role="img" aria-label="'+esc(c.title)+', up to '+nice(mx)+' '+esc(c.unit)+'">'+grid+lines+'</svg>'+
    '<div class="mxx" aria-hidden="true"><span>'+hm(t0)+'</span><span>'+hm(t1)+'</span></div></div><div class="mxlegend">'+last+'</div>';
}
function mxLoad(){
  var id=JS.sel; if(id==null||JS.ptab!=="Metrics"||!MX.cat) return;
  mxChosen().forEach(function(k){
    fetch("api/metrics?job="+encodeURIComponent(id)+"&key="+k+"&mins="+MX.mins,{cache:"no-store"}).then(function(x){return x.json()}).then(function(d){
      if(JS.sel!==id||JS.ptab!=="Metrics") return; MX.data[k]=d; var el=$("#mx-"+k); if(el) el.innerHTML=mxDraw(d,k);
    }).catch(function(){});
  });
}
function metricsTimer(){ clearInterval(MX.timer); MX.timer=null; if(JS.ptab==="Metrics"&&JS.sel!=null){ MX.data={}; mxLoad(); MX.timer=setInterval(mxLoad,30000); } }
document.addEventListener("change",function(e){
  var t=e.target; if(!t||!t.closest||!t.closest("#panel")) return;
  if(t.id==="mx-mins"){ MX.mins=parseInt(t.value,10)||30; MX.data={}; switchPanelTab("Metrics"); }
  else if(t.getAttribute&&t.getAttribute("data-mx")){ var k=t.getAttribute("data-mx"), v=mxChosen().filter(function(x){return x!==k}); if(t.checked) v.push(k);
    v=MX.cat.map(function(c){return c.key}).filter(function(x){return v.indexOf(x)>=0}); mxSave(v); switchPanelTab("Metrics"); var m=$("#panel .mxmenu"); if(m) m.open=true; }
});
/* Delete and Remove act only after the button is held down for a second: a stray click does nothing but say so. */
var HOLD_SEL='button[data-rm]:not(#chat-files *),[data-rv=remove],[data-dv=remove],[data-dv=delete],[data-md=remove],[data-md=delete],#md-del,button[data-jhide],button[data-restart],button[data-start=resume],button[data-cancel]', HOLD_GO='[data-restart],[data-start=resume]', HOLD_MS=1000;
(function(){
  var cur=null;
  function stop(){ if(!cur) return; clearTimeout(cur.t); cur.b.classList.remove("holding"); cur=null; }
  function start(b){ stop(); b.classList.add("holdb"); if(b.matches(HOLD_GO)) b.classList.add("holdok"); void b.offsetWidth; b.classList.add("holding");
    cur={b:b,t:setTimeout(function(){ var x=cur.b; stop(); x.setAttribute("data-sure","1"); x._held=true; x.click(); x._held=false;
      if(x.matches("[data-start=resume]")&&x.isConnected){ x.classList.add("busy"); x._label=x.innerHTML; x.innerHTML='<span class="bspin" aria-hidden="true"></span>Opening…';
        var back=function(){ if(x.isConnected){ x.classList.remove("busy"); x.innerHTML=x._label; } }; setTimeout(back,$("#startbox").open?300:2500); } },HOLD_MS)}; }
  document.addEventListener("pointerdown",function(e){ if(e.button) return; var b=e.target.closest&&e.target.closest(HOLD_SEL); if(b&&!b.disabled) start(b); },true);
  ["pointerup","pointercancel","pointerleave","dragstart"].forEach(function(n){ document.addEventListener(n,function(e){ if(cur&&(n!=="pointerleave"||e.target===cur.b)) stop(); },true); });
  document.addEventListener("keydown",function(e){ if((e.key==="Enter"||e.key===" ")&&!e.repeat){ var b=e.target.closest&&e.target.closest(HOLD_SEL); if(b){ e.preventDefault(); start(b); } } },true);
  document.addEventListener("keyup",function(e){ if(e.key==="Enter"||e.key===" ") stop(); },true);
  document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest(HOLD_SEL); if(!b||b._held) return;
    e.stopImmediatePropagation(); e.preventDefault(); toast("Hold the button down to "+(b.textContent.trim().toLowerCase()||"confirm")+"."); },true);
  document.addEventListener("mouseover",function(e){ var b=e.target.closest&&e.target.closest(HOLD_SEL); if(b&&!b.hasAttribute("data-holdt")){ b.setAttribute("data-holdt","1"); b.title=(b.title?b.title+" ":"")+"Hold to confirm."; } });
})();
(function(){ var c=document.getElementById("home-charts"), g=document.getElementById("home-vis"); if(!c||!g) return;
  var off=false; try{ off=localStorage.getItem("exaai.homeCharts")==="off"; }catch(e){}
  function apply(){ g.hidden=!c.checked; try{ localStorage.setItem("exaai.homeCharts",c.checked?"on":"off"); }catch(e){} if(c.checked) window.dispatchEvent(new Event("resize")); }
  c.checked=!off; apply(); c.addEventListener("change",apply); })();
function jselect(id,keepTab){ if(!keepTab) JS.ptab="Summary"; JS.sel=id; markSel(); drawPanel(false); }

/* menus: New job, row actions, kinds, account, help */
var popFor=null;
/* Menus open when the mouse rests on their button, and close soon after it leaves both the button and the menu. A click
   still opens and closes them (and is the only way on touch screens and from the keyboard). */
var HOVER_MENU="[data-menu],#b-new,#b-kind,#bellbtn,#helpbtn,#who";
(function(){
  var openT=0, closeT=0;
  function mouse(e){ if(e.pointerType!=="mouse") return false; try{ return localStorage.getItem("exaai.hoverMenus")!=="off"; }catch(x){ return true; } }
  document.addEventListener("pointerover",function(e){ if(!mouse(e)) return;
    var b=e.target.closest&&e.target.closest(HOVER_MENU), inPop=e.target.closest&&e.target.closest("#pop");
    if(b||inPop) clearTimeout(closeT);
    if(b&&popFor!==b){ clearTimeout(openT); openT=setTimeout(function(){ if(b.matches(":hover")&&popFor!==b){ b._hov=Date.now(); b.click(); } },120); }
  });
  document.addEventListener("pointerout",function(e){ if(!mouse(e)) return;
    var from=e.target.closest&&(e.target.closest(HOVER_MENU)||e.target.closest("#pop")), to=e.relatedTarget&&e.relatedTarget.closest&&(e.relatedTarget.closest(HOVER_MENU)||e.relatedTarget.closest("#pop"));
    if(from&&!to){ clearTimeout(openT); if(popFor&&popFor.matches(HOVER_MENU)) { clearTimeout(closeT); closeT=setTimeout(function(){ if(popFor&&popFor.matches(HOVER_MENU)&&!popFor.matches(":hover")&&!$("#pop").matches(":hover")&&!window.BELL_SWIPE) closePop(); },300); } }
  });
  document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest(HOVER_MENU);       // a click just after the hover opened it keeps it open
    if(b&&popFor===b&&b._hov&&e.isTrusted&&Date.now()-b._hov<1500){ e.stopImmediatePropagation(); } },true);
})();
function openPop(btn,html,cls){
  var p=$("#pop"); p.className="pop "+(cls||""); p.innerHTML=html; var r=btn.getBoundingClientRect();
  var w=p.offsetWidth, h=p.offsetHeight, x=Math.min(r.right-w,innerWidth-w-8); if(x<8) x=8; var y=r.bottom; if(y+h>innerHeight-8) y=Math.max(8,r.top-h);
  p.style.left=x+"px"; p.style.top=y+"px"; if(popFor) popFor.setAttribute("aria-expanded","false"); popFor=btn; btn.setAttribute("aria-expanded","true");
  requestAnimationFrame(function(){ p.classList.add("on"); var f=p.querySelector("button:not([disabled]),input,a"); if(f&&!(btn._hov&&Date.now()-btn._hov<400)) f.focus({preventScroll:true}); });
}
function closePop(){ clearTimeout(closePop.t); $("#pop").classList.remove("on"); if(popFor){ popFor.setAttribute("aria-expanded","false"); popFor=null; } }
/* A menu stays while the pointer is over it or its button, and closes shortly after the pointer leaves both. */
document.addEventListener("mouseover",function(e){
  if(!popFor) return;
  var inside=e.target.closest&&(e.target.closest("#pop")||e.target.closest("[aria-expanded=true]")===popFor);
  clearTimeout(closePop.t); if(!inside) closePop.t=setTimeout(closePop,350);
});
function popItem(o){
  var inner=(o.ic&&MENU_ICONS[o.ic]?'<span class="pic">'+MENU_ICONS[o.ic]+'</span>':'')+'<span>'+esc(o.t)+(o.d?'<span class="d">'+esc(o.d)+'</span>':'')+'</span>'+(o.tag?'<span class="tag">'+esc(o.tag)+'</span>':'');
  if(o.href&&!o.off) return '<a class="two xmi" role="menuitem" href="'+esc(o.href)+'"'+(o.href.charAt(0)==="#"?"":' target="_blank" rel="noopener"')+'>'+inner+'</a>';
  return '<button type="button" class="two xmi'+(o.off?" off":"")+'" role="menuitem" '+(o.attrs||"")+(o.off?" disabled":"")+'>'+inner+'</button>';
}
function popGroup(title,items){ items=items.filter(Boolean); return items.length?(title?'<div class="pmh">'+esc(title)+'</div>':'')+items.map(popItem).join(""):""; }
var DL={data:{ic:"data",t:"From Hugging Face",d:"Download a dataset and keep it as a version",attrs:'data-act="dl-dataset"'},
        model:{ic:"box",t:"Download from Hugging Face",d:"A base model, into a folder you choose",attrs:'data-act="dl-model"'},
        updata:{ic:"up",t:"Upload from your computer",d:"Data files from this computer, kept as a version",attrs:'data-act="up-data"'},
        upmodel:{ic:"up",t:"Upload from your computer",d:"A model folder from this computer",attrs:'data-act="up-model"'}},
    DEPLOY={ic:"chat",t:"Start inference",d:"Serve a model for chat and testing",attrs:'data-open="serve"'};
function planned(t,d){ return {ic:"play",t:t,d:d,tag:"Planned",off:true}; }   /* on the roadmap: shown, not yet usable */
var PLANNED={synth:planned("Synthetic data","Generate training examples with a larger model"),
  cpt:planned("Continued pretraining","Keep pretraining a base model on new text"),
  distil:planned("Distillation","Train a small model from a large one"),
  pref:planned("Preference tuning","DPO on chosen and rejected answers"),
  agent:planned("Agent evaluation","Run a model on tool-use tasks and keep the traces")};
function pageMenu(name){
  var o=offer(), P=PLANNED;
  return ({"data-add":popGroup("",[DL.updata,DL.data,o.dataadd]),
    "data-process":popGroup("",[o.clean,o.split,o.prep]),
    "train-new":popGroup("Fine-tune",[o.text,o.image])+"<hr>"+popGroup("",[o.train,o.sweep]),
    "train-more":popGroup("",[o.resume,o.recommend]),
    "eval-new":popGroup("",[o.bench,o.judge]),
    "eval-more":popGroup("",[o.owntest]),
    "model-add":popGroup("",[DL.upmodel,DL.model,o.modeladd]),
    "model-more":popGroup("",[o.register,o.export])})[name]||"";
}
function newJobMenu(){
  var o=offer(), P=PLANNED;
  return [popGroup("Data",[o.clean,o.split,o.prep]),
    popGroup("Training",[o.text,o.image,o.train,o.sweep,o.resume]),
    popGroup("Evaluation",[o.bench,o.judge]),
    popGroup("Inference",[DEPLOY,o.export])].join("<hr>");
}
function rowPop(r){                                   /* MLflow and the log are in the side panel: the menu keeps the rest */
  var L=jlinks(r), live=/running|serving|queued/.test(r.st), groups=[];
  var open=(L.ray?'<a role="menuitem" href="'+esc(L.ray)+'" target="_blank" rel="noopener">Ray Dashboard</a>':'')+
    (r.st==="serving"&&r.j.share?'<button type="button" role="menuitem" data-toaccess="1">API access</button>':r.st==="serving"&&r.j.serve&&r.j.serve.ready?'<button type="button" role="menuitem" data-chat="'+r.id+'">Open chat</button>':'');
  if(open) groups.push(open);
  if(live) groups.push('<button type="button" role="menuitem" class="danger" data-jopen="'+r.id+'" data-jcancel="1">'+(r.st==="serving"?"Stop endpoint…":"Cancel job…")+'</button>');
  else {
    if(/failed|cancelled|completed/.test(r.st)&&(r.k==="serve"||r.k==="eval"||(r.k==="train"&&r.st==="completed"))) groups.push('<button type="button" role="menuitem" data-jopen="'+r.id+'">Restart…</button>');
    if((r.st==="failed"||r.st==="cancelled")&&r.k==="train") groups.push((canResume(r)?'<button type="button" role="menuitem" data-start="resume" data-run="'+esc(r.run.run_id)+'">Resume</button>':'')+'<button type="button" role="menuitem" data-jopen="'+r.id+'">Restart…</button>');
    groups.push('<button type="button" role="menuitem" data-jhide="'+r.id+'" title="Take it off this list. Its log, files and MLflow run stay.">Remove</button>');
  }
  return groups.join("<hr>");
}
function kindPop(){
  var present={}; jrows().forEach(function(r){ present[r.kind]=1; });
  var ks=Object.keys(JKIND).map(function(k){return JKIND[k]}).filter(function(k){return present[k]||JS.kinds.indexOf(k)>=0});
  return '<div class="pmh">Show these kinds</div>'+(ks.length?ks.map(function(k){return '<label><input type="checkbox" data-k="'+esc(k)+'"'+(JS.kinds.indexOf(k)>=0?" checked":"")+'>'+esc(k)+'</label>'}).join(""):'<div class="pmh">No jobs yet</div>')+'<hr><button type="button" data-kclear>Show all kinds</button>';
}
function kindLabel(){ $("#kind-l").textContent=JS.kinds.length?JS.kinds.length+(JS.kinds.length>1?" kinds":" kind"):"All kinds"; }
function copyText(t,said,btn){ (navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(function(){ btn?copiedTick(btn):toast(said); }).catch(function(){ window.prompt("Copy this:",t); }); }
/* A copy button says it worked with a tick in place, not a toast. */
var SPARK='<span class="spk" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></span>';
function rowCopied(row){
  var a=row.querySelector(".acp"); if(!a) return;
  if(a._t) clearTimeout(a._t); else a._h=a.innerHTML;
  a.innerHTML='<span class="tkw">'+ic("check")+SPARK+'</span><span class="acl">Copied</span>'; a.classList.add("done"); row.setAttribute("aria-label","Path copied");
  a._t=setTimeout(function(){ a.innerHTML=a._h; a.classList.remove("done"); row.removeAttribute("aria-label"); a._t=0; },1600);
}
/* A finished action on a main button: the button turns green and draws a circle with a tick, no message. */
function doneTick(btn,said){
  var html=btn.innerHTML; btn.style.minWidth=btn.offsetWidth+"px"; btn.classList.add("okdone"); btn.setAttribute("aria-label",said||"Done");
  btn.innerHTML='<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg>';
  setTimeout(function(){ btn.innerHTML=html; btn.classList.remove("okdone"); btn.removeAttribute("aria-label"); btn.style.minWidth=""; },1600);
}
function copiedTick(btn,said){
  if(btn._tick) clearTimeout(btn._tick); else { btn._html=btn.innerHTML; btn.style.minWidth=btn.offsetWidth+"px"; }
  btn.innerHTML='<span class="tkw">'+ic("check")+SPARK+'</span>'; btn.classList.add("copied"); btn.setAttribute("aria-label",said||"Copied");
  btn._tick=setTimeout(function(){ btn.innerHTML=btn._html; btn.classList.remove("copied"); btn.removeAttribute("aria-label"); btn.style.minWidth=""; btn._tick=0; },1500);
}
function batchCancel(){
  var ids=Object.keys(JS.checked).filter(function(k){return JS.checked[k]}).map(Number), live=jrows().filter(function(r){ return ids.indexOf(r.id)>=0&&/running|serving|queued/.test(r.st); });
  if(!live.length){ toast("None of the selected jobs is still running or queued."); return; }
  if(!(JS.batchArmed&&Date.now()<JS.batchArmed)){ JS.batchArmed=Date.now()+5000; syncChecks(); setTimeout(function(){ if(JS.batchArmed&&Date.now()>=JS.batchArmed){ JS.batchArmed=0; syncChecks(); } },5200); return; }
  JS.batchArmed=0;
  Promise.all(live.map(function(r){ return api("api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Requested-With":"bhaskera"},body:JSON.stringify({action:"start",kind:"cancel",job:String(r.id)})}).then(function(x){ return x.j&&x.j.ok; }).catch(function(){ return false; }); }))
    .then(function(ok){ var n=ok.filter(Boolean).length; toast(n+" of "+live.length+(live.length===1?" job":" jobs")+" cancelled."+(n<live.length?" Open a job that is still listed to see why.":"")); JS.checked={}; refresh(); });
}
function hideJobs(ids){
  postLaunch({kind:"jobs",action:"remove",ids:ids}).then(function(r){
    if(r.j&&r.j.ok){ ids.forEach(function(i){ delete JS.checked[i]; }); if(JS.sel!=null&&ids.indexOf(String(JS.sel))>=0) jselect(null); toast(ids.length===1?"Removed from the list.":ids.length+" jobs removed from the list."); refresh(); }
    else toast((r.j&&r.j.error)||"Could not remove that.");
  }).catch(function(){ toast("The page could not reach the hub."); });
}
function batchHide(){
  var ids=Object.keys(JS.checked).filter(function(k){return JS.checked[k]}).map(Number), ended=jrows().filter(function(r){ return ids.indexOf(r.id)>=0&&!/running|serving|queued/.test(r.st); });
  if(!ended.length){ toast("Only jobs that have ended can be removed from the list."); return; }
  hideJobs(ended.map(function(r){ return String(r.id); }));
}
function batchLogs(){
  var ids=Object.keys(JS.checked).filter(function(k){return JS.checked[k]});
  toast("Collecting "+ids.length+(ids.length===1?" log":" logs")+" …",{busy:true});
  Promise.all(ids.map(function(id){ return fetch("api/log?job="+id+"&lines=1000",{cache:"no-store"}).then(function(r){return r.json()}).then(function(d){ return "===== job "+id+(d.path?" · "+d.path:"")+" =====\n"+(d.error||(d.lines||[]).join("\n")); }).catch(function(){ return "===== job "+id+" =====\nThe log could not be loaded."; }); }))
    .then(function(parts){ var a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([parts.join("\n\n")+"\n"],{type:"text/plain"})); a.download="exaai-logs-"+ids.join("-").slice(0,60)+".txt"; document.body.appendChild(a); a.click(); setTimeout(function(){ URL.revokeObjectURL(a.href); a.remove(); },1000); toast("Logs saved as one text file (the last 1,000 lines of each)."); });
}

document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("#panel [data-jhide]"); if(!b) return; hideJobs([b.getAttribute("data-jhide")]); });
document.addEventListener("click",function(e){
  var t=e.target, b;
  if(t.closest("#pop")){
    if((b=t.closest("[data-jopen]"))){ closePop(); go("home"); jselect(Number(b.getAttribute("data-jopen"))); if(b.getAttribute("data-jcancel")) setTimeout(function(){ var c=$("#panel [data-cancel]"); if(c) c.focus(); },300); return; }
    if((b=t.closest("[data-jhide]"))){ closePop(); hideJobs([b.getAttribute("data-jhide")]); return; }
    if((b=t.closest("[data-jcopy]"))){ closePop(); copyText(b.getAttribute("data-jcopy"),"Job ID copied."); return; }
    var kc=t.closest("input[data-k]");
    if(kc){ var k=kc.getAttribute("data-k"), i=JS.kinds.indexOf(k); if(kc.checked&&i<0) JS.kinds.push(k); if(!kc.checked&&i>=0) JS.kinds.splice(i,1); kindLabel(); JS.page=0; drawJobs(true); return; }
    if(t.closest("[data-kclear]")){ JS.kinds=[]; kindLabel(); drawJobs(true); closePop(); return; }
    if(t.closest("a[role=menuitem],button[role=menuitem]")&&!t.closest(".off")&&!t.closest("[data-act=wd-copy]")) setTimeout(closePop,0);
    return;
  }
  if(popFor&&!t.closest("[aria-haspopup]")&&!t.closest("#pop [data-act=wd-copy]")&&!window.KEEP_POP) closePop();
  if((b=t.closest("#b-new"))){ popFor===b?closePop():openPop(b,newJobMenu(),"pwide"); return; }
  if((b=t.closest("[data-menu]"))){ popFor===b?closePop():openPop(b,pageMenu(b.getAttribute("data-menu")),"pwide"); return; }
  if((b=t.closest("#b-kind"))){ popFor===b?closePop():openPop(b,kindPop()); return; }
  if((b=t.closest("#helpbtn"))){ popFor===b?closePop():openPop(b,MENUS.docs,"pwide"); return; }
  if((b=t.closest("#who"))){ popFor===b?closePop():openPop(b,MENUS.user,"pwide"); return; }
  if((b=t.closest(".ovb"))){ var r=jrow(Number(b.getAttribute("data-ov"))); if(r){ popFor===b?closePop():openPop(b,rowPop(r)); } return; }
  if((b=t.closest("#bellbtn"))){ popFor===b?closePop():openPop(b,bellMenu(),"pwide"); return; }
  if((b=t.closest("input[data-c]"))){ JS.checked[b.getAttribute("data-c")]=b.checked; syncChecks(); return; }
  if(t.closest("#cball")){ var on=t.checked; jvisible().forEach(function(x){ JS.checked[x.id]=on; }); document.querySelectorAll("input[data-c]").forEach(function(c){ c.checked=on; }); syncChecks(); return; }
  if(t.closest("td.cb")) return;
  if((b=t.closest("#rows [data-jcp]"))){ var jid=b.getAttribute("data-jcp"); (navigator.clipboard?navigator.clipboard.writeText(jid):Promise.reject()).then(function(){ copiedTick(b,"Job ID copied"); }).catch(function(){ window.prompt("Copy this:",jid); }); return; }
  if((b=t.closest("#rows [data-jdel]"))){ hideJobs([b.getAttribute("data-jdel")]); return; }
  if((b=t.closest("#rows tr[data-id]"))&&!t.closest("a,button")){ var id=Number(b.getAttribute("data-id")); jselect(JS.sel===id?null:id); return; }
  if((b=t.closest("#stabs button"))){ setTab(b.getAttribute("data-t")); return; }
  if((b=t.closest("[data-tab]"))){ e.preventDefault(); go("home"); setTab(b.getAttribute("data-tab")); var dt=$("#jobs .dt"); if(dt) dt.scrollIntoView({behavior:"smooth",block:"start"}); return; }
  if((b=t.closest("#jobs th.sortable"))){ var k2=b.getAttribute("data-k"); JS.sort=JS.sort.k===k2?{k:k2,dir:-JS.sort.dir}:{k:k2,dir:k2==="name"||k2==="kind"?1:-1}; drawJobs(true); return; }
  if(t.closest("#pgprev")){ JS.page=Math.max(0,JS.page-1); drawJobs(true); return; }
  if(t.closest("#pgnext")){ JS.page++; drawJobs(true); return; }
  if(t.closest("#pclose")){ jselect(null); return; }
  if((b=t.closest("#panel .ptabs button"))){ switchPanelTab(b.getAttribute("data-p")); return; }
  if(t.closest("#logcopy")){ copyText((JS.logLines||[]).join("\n"),"Log copied.",t.closest("#logcopy")); return; }
  if((b=t.closest("#fnote-v"))){ jselect(Number(b.getAttribute("data-jopen"))); return; }
  if((b=t.closest("#fnote-x"))){ JS.dismissed=b.getAttribute("data-id"); try{ sessionStorage.setItem("exaai-note-dismissed",JS.dismissed); }catch(_){ } $("#fnote").classList.add("gone"); return; }
  if(t.closest("#b-bcancel")){ batchCancel(); return; }
  if(t.closest("#b-bhide")){ batchHide(); return; }
  if(t.closest("#b-blogs")){ batchLogs(); return; }
  if(t.closest("#b-bclear")){ JS.checked={}; document.querySelectorAll("input[data-c]").forEach(function(c){ c.checked=false; }); syncChecks(); return; }
  if((b=t.closest(".ngh"))){ var g=b.parentNode; g.classList.toggle("closed"); b.setAttribute("aria-expanded",!g.classList.contains("closed")); saveNav(); return; }
  if(t.closest("#navbtn")){ var o=document.body.classList.toggle("nav"); $("#navbtn").setAttribute("aria-expanded",o); return; }
  if(t.closest("#scrim")||t.closest("#sidenav .ni")){ document.body.classList.remove("nav"); }
});
document.addEventListener("change",function(e){ if(e.target.id==="loglevel") paintLog(); if(e.target.id==="logfollow"){ JS.logFollow=e.target.checked; if(e.target.checked) paintLog(); } });
$("#jq").addEventListener("input",function(e){ JS.q=e.target.value; JS.page=0; drawJobs(true); });
/* the search at the top: jobs, training runs, models and datasets in one list; picking one opens it */
var GS={hits:[],i:0};
function gsFind(q){
  q=q.trim().toLowerCase(); if(!q) return [];
  var has=function(){ return Array.prototype.join.call(arguments," ").toLowerCase().indexOf(q)>=0; }, out=[];
  jrows().filter(function(r){ return has(r.name,r.id,r.kind,r.part); }).slice(0,6).forEach(function(r){ out.push({g:"Jobs",t:r.name,d:r.kind+" · #"+r.id+" · "+(JSTATE[r.st]?JSTATE[r.st].t:r.st),go:function(){ go("home"); jselect(r.id); }}); });
  ((state&&state.runs)||[]).filter(function(r){ return has(r.name,r.job,r.group,r.run_id); }).slice(0,6).forEach(function(r){ out.push({g:"Training runs",t:r.name,d:(r.job?"#"+r.job+" · ":"")+String(r.status||"").toLowerCase()+(r.started?" · "+ago(r.started):""),go:function(){ go("train"); runDetails(r.run_id); }}); });
  (regModels||[]).forEach(function(m){ (m.refs||[]).forEach(function(v){ if(out.filter(function(x){ return x.g==="Models"; }).length<6&&has(m.name,v.run_name,v.base_model,(v.aliases||[]).join(" "))) out.push({g:"Models",t:m.name+" v"+v.version,d:"Trained"+(v.run_name?" · from "+v.run_name:""),go:function(){ go("registry"); analyseModel(m.name,v.version); }}); }); });
  ((pathOpts&&pathOpts.model_dirs)||[]).forEach(function(m){ if(out.filter(function(x){ return x.g==="Models"; }).length<8&&has(m.name,m.folder,m.repo,m.base)) out.push({g:"Models",t:m.name,d:m.source==="merged"?"Full model":m.source==="folder"?"Added folder":m.source==="upload"?"Uploaded":"Hugging Face",go:function(){ go("registry"); modelDetails(m.path); }}); });
  ((pathOpts&&pathOpts.datasets)||[]).filter(function(d){ return has(d.name,d.versions.map(function(v){ return (v.label||"")+" "+(v.source&&v.source.repo||""); }).join(" ")); }).slice(0,6).forEach(function(d){ var v=d.versions[0]; out.push({g:"Datasets",t:d.name,d:"v"+v.version+" · "+(v.kind==="tokenized"?"tokenised":"raw")+(v.rows!=null?" · "+Number(v.rows).toLocaleString()+" rows":""),go:function(){ go("datasets"); analyseData(d.name,v.version); }}); });
  return out;
}
function gsShow(){
  var inp=$("#gsearch"), box=$("#gres"), q=inp.value; GS.hits=gsFind(q); GS.i=0;
  if(!q.trim()){ gsHide(); return; }
  var g=null, h="";
  GS.hits.forEach(function(x,i){ if(x.g!==g){ g=x.g; h+='<div class="gh">'+esc(g)+'</div>'; } h+='<button type="button" role="option" data-gi="'+i+'" class="'+(i===0?"on":"")+'"><b>'+esc(x.t)+'</b><span>'+esc(x.d)+'</span></button>'; });
  box.innerHTML=h||'<div class="gnone">Nothing found for “'+esc(q.trim())+'”</div>';
  var r=inp.closest(".search").getBoundingClientRect(); box.style.left=r.left+"px"; box.style.top=(r.bottom+4)+"px"; box.style.width=r.width+"px";
  box.hidden=false; inp.setAttribute("aria-expanded","true");
}
function gsHide(){ $("#gres").hidden=true; $("#gsearch").setAttribute("aria-expanded","false"); }
function gsPick(i){ var x=GS.hits[i]; if(!x) return; gsHide(); $("#gsearch").blur(); x.go(); }
$("#gsearch").addEventListener("input",gsShow);
$("#gsearch").addEventListener("focus",function(){ if(this.value.trim()) gsShow(); });
$("#gsearch").addEventListener("keydown",function(e){
  if(e.key==="Enter"){ e.preventDefault(); gsPick(GS.i); return; }
  if(e.key==="Escape"){ gsHide(); this.blur(); return; }
  if(e.key==="ArrowDown"||e.key==="ArrowUp"){ e.preventDefault(); if(!GS.hits.length) return; GS.i=(GS.i+(e.key==="ArrowDown"?1:-1)+GS.hits.length)%GS.hits.length;
    document.querySelectorAll("#gres button").forEach(function(b){ var on=Number(b.getAttribute("data-gi"))===GS.i; b.classList.toggle("on",on); if(on) b.scrollIntoView({block:"nearest"}); }); }
});
$("#gres").addEventListener("mousedown",function(e){ var b=e.target.closest("[data-gi]"); if(b){ e.preventDefault(); gsPick(Number(b.getAttribute("data-gi"))); } });
document.addEventListener("mousedown",function(e){ if(!e.target.closest("#gres,.search")) gsHide(); });
addEventListener("resize",gsHide);
document.addEventListener("keydown",function(e){
  var tag=(e.target.tagName||"").toLowerCase(), typing=tag==="input"||tag==="select"||tag==="textarea"||e.target.isContentEditable;
  if(document.querySelector("dialog[open]")) return;
  if(e.key==="Escape"){ if(popFor){ var pf=popFor; closePop(); pf.focus(); return; } if(document.body.classList.contains("nav")){ document.body.classList.remove("nav"); return; } if(JS.sel!=null&&routeName()==="home") jselect(null); return; }
  if(e.key==="/"&&!typing){ e.preventDefault(); $("#gsearch").focus(); return; }
  if(typing||routeName()!=="home") return;
  if(/^(ArrowDown|ArrowUp|j|k)$/.test(e.key)){
    var r=jvisible(), i=r.map(function(x){return x.id}).indexOf(JS.sel), n=/ArrowDown|j/.test(e.key)?i+1:i-1;
    if(n>=0&&n<r.length){ e.preventDefault(); JS.page=Math.floor(n/pgSize("j")); drawJobs(false); jselect(r[n].id,true); var tr=$('#rows tr[data-id="'+r[n].id+'"]'); if(tr) tr.scrollIntoView({block:"nearest",behavior:"smooth"}); }
  }
});
addEventListener("resize",function(){ cink($("#stabs")); cink($("#panel .ptabs")); closePop(); });
$("#content").addEventListener("scroll",function(){ if(popFor) closePop(); },{passive:true});
if(document.fonts) document.fonts.ready.then(function(){ cink($("#stabs")); cink($("#panel .ptabs")); });
function saveNav(){ try{ localStorage.setItem("exaai-nav2",JSON.stringify(Array.prototype.map.call(document.querySelectorAll("#sidenav .ng"),function(g){ return g.classList.contains("closed")?0:1; }))); }catch(e){} }
(function(){ try{ var v=JSON.parse(localStorage.getItem("exaai-nav2")||"null"); if(v) document.querySelectorAll("#sidenav .ng").forEach(function(g,i){ if(v[i]!=null){ g.classList.toggle("closed",!v[i]); g.querySelector(".ngh").setAttribute("aria-expanded",!!v[i]); } }); }catch(e){} })();
loadGpus(); setInterval(loadGpus,30000);

route();                                          /* the page opened at an address like #/serve shows that page, not the home page */
/* a reload shows the last answers at once (kept for this tab only), then the fresh ones replace them */
(function(){
  var st=kept("state"), g=kept("gpus"), o=kept("launch");
  try{ if(o){ regModels=o.models||[]; pathOpts=o; renderModels(); renderMenus(); renderData(); } }catch(e){}
  try{ if(st){ state=st; render(); } }catch(e){}
  try{ if(g){ JS.gpus=g; drawNodes(); } }catch(e){}
})();
refresh(); loadModels(); pollTask(); setInterval(function(){ loadModels(); if(!TASKS.some(live)) pollTask(); }, 30000); setInterval(refresh, 8000); setInterval(function(){ clock(); tickTimes(); }, 1000);

/* clearing: a cross in each search box, and "Clear filters" when any filter of a list is set */
["gsearch","jq","mq","dq"].forEach(function(id){
  var i=$("#"+id); if(!i) return;
  var x=document.createElement("button"); x.type="button"; x.className="sx"; x.hidden=true; x.setAttribute("aria-label","Clear search"); x.textContent="\u00d7";
  i.parentNode.insertBefore(x,i.nextSibling);
  x.addEventListener("click",function(e){ e.preventDefault(); i.value=""; i.dispatchEvent(new Event("input",{bubbles:true})); i.focus(); });
  i.addEventListener("input",function(){ x.hidden=!i.value; });
});
function fclrOn(k){
  if(k==="j") return !!(JS.q||JS.tab!=="all"||JS.kinds.length);
  if(k==="r") return !!(query||filter);
  return !!(RF[k].q||RF[k].tab!=="all"||RF[k].src.length);
}
function fclrSync(){ Array.prototype.forEach.call(document.querySelectorAll("[data-fclr]"),function(b){ b.hidden=!fclrOn(b.getAttribute("data-fclr")); }); }
function fclrDo(k){
  var sx=function(id){ var i=$("#"+id); i.value=""; var x=i.nextSibling; if(x&&x.className==="sx") x.hidden=true; };
  if(k==="j"){ JS.q=""; sx("jq"); JS.tab="all"; JS.kinds=[]; kindLabel(); JS.page=0; drawJobs(true); }
  else if(k==="r"){ query=""; $("#q").value=""; filter=""; PG.r=0; Array.prototype.forEach.call($("#filter").querySelectorAll("button"),function(x){ x.setAttribute("aria-pressed",x.getAttribute("data-f")===""?"true":"false"); x.classList.toggle("on",x.getAttribute("data-f")===""); }); if(state) renderRuns(); }
  else { RF[k]={q:"",tab:"all",src:[]}; sx(k+"q"); rfDraw(k); }
  fclrSync();
}
document.addEventListener("click",function(e){ var b=e.target.closest&&e.target.closest("[data-fclr]"); if(b){ fclrDo(b.getAttribute("data-fclr")); setTimeout(function(){ try{
    FSEARCH.forEach(function(id){ var el=document.getElementById(id); if(el&&!el.value) localStorage.removeItem("exa-fq-"+id); });
    document.querySelectorAll(".tabs[id]").forEach(function(c){ var f=c.querySelector("button"); if(f&&f.classList.contains("on")) localStorage.removeItem("exa-ft-"+c.id); }); }catch(x){} },0); return; } setTimeout(fclrSync,0); });
document.addEventListener("input",function(){ setTimeout(fclrSync,0); });
document.addEventListener("change",function(){ setTimeout(fclrSync,0); });
/* GPUs free on the cluster: asked for when the button is opened, from sinfo through the page's server. */
function renderGpus(d){
  var rows=(d.partitions||[]);
  if(!rows.length) return '<b>Free GPUs</b><p class="muted" style="margin:6px 0 0">'+esc(d.error||"No GPU partitions found.")+'</p>';
  return '<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px"><b>Free GPUs now</b><span class="muted">from Slurm</span></div>'+
    '<table><thead><tr><th>Partition</th><th>Free GPUs</th><th>Free nodes</th><th>Busy</th><th>Reserved</th><th>Down</th><th>GPUs / node</th></tr></thead><tbody>'+
    rows.map(function(r){ return '<tr'+(r.up?'':' class="zero" title="Partition is not up"')+'><td class="mono">'+esc(r.partition)+(r.up?'':' (down)')+'</td>'+
      '<td class="free'+(r.free_gpus?'':' zero')+'">'+r.free_gpus+'<span class="muted"> / '+r.gpus+'</span></td><td>'+r.free_nodes+'</td><td>'+r.busy_nodes+'</td><td>'+(r.reserved_nodes||0)+'</td><td>'+r.down_nodes+'</td><td>'+r.gpus_per_node+'</td></tr>'; }).join("")+
    '</tbody></table><p class="muted" style="margin:8px 0 0;font-size:12.5px">Counts whole idle nodes; reserved nodes are held for a reservation and are not free. Partitions share nodes, so the same GPU can appear in more than one row.</p>';
}
(function(){
  var btn=$("#gpubtn"), pop=$("#gpupop"); if(!btn) return;
  function close(){ pop.hidden=true; btn.setAttribute("aria-expanded","false"); }
  btn.addEventListener("click",function(e){
    e.stopPropagation();
    if(!pop.hidden){ if(e.isTrusted&&btn._hov&&Date.now()-btn._hov<1500) return; return close(); }
    pop.hidden=false; btn.setAttribute("aria-expanded","true"); pop.innerHTML='<span class="muted">Updating…</span>';
    fetch("api/gpus",{headers:{"X-Requested-With":"bhaskera"}}).then(function(r){return r.json()}).then(function(d){ if(!pop.hidden) pop.innerHTML=renderGpus(d); })
      .catch(function(){ pop.innerHTML='<span class="muted">Could not ask the cluster.</span>'; });
  });
  document.addEventListener("click",function(e){ if(!pop.hidden&&!e.target.closest(".gpuw")) close(); });
  var w=btn.closest(".gpuw"), ht=0;                     /* opens when the mouse rests on it, like the other menus */
  w.addEventListener("pointerenter",function(e){ if(e.pointerType!=="mouse") return; clearTimeout(ht); if(pop.hidden) ht=setTimeout(function(){ if(pop.hidden&&w.matches(":hover")){ btn.click(); btn._hov=Date.now(); } },120); });
  w.addEventListener("pointerleave",function(e){ if(e.pointerType!=="mouse") return; clearTimeout(ht); ht=setTimeout(function(){ if(!w.matches(":hover")) close(); },300); });
  document.addEventListener("keydown",function(e){ if(e.key==="Escape"&&!pop.hidden){ close(); btn.focus(); } });
})();
})();
</script>
</body>
</html>
"""
