"""Browser acceptance checks with isolated API fixtures; never touches live holdings.

Run against a static web server on 8877. Screenshots contain synthetic test data.
"""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'frontend'
OUT.mkdir(parents=True, exist_ok=True)
params = dict(max_positions=3, hold_days=3, stop_loss=-.03,
              entry_min_open_gap_pct_chg=1.55, entry_max_open_gap_pct_chg=4.1,
              entry_min_high_from_open_pct_chg=2.4, day2_max_volume_ratio=1.8,
              day2_min_close_position=.45, day2_max_upper_shadow=.06,
              day2_min_close_vs_day1_close=.998)
items = [dict(symbol=f'{i+1:06}.SZ',name=n,status=st,price=pr,pct_chg=pc,
              open=12.2,open_min_price=12.1,open_max_price=12.8,
              intraday_break_price=12.9,suggested_buy_price=12.85,
              trade_worth_probability=.68-i*.05,quote_time='14:56:03',
              day1_date='2026-10-27',day2_date='2026-10-28',day1_pct_chg=10,
              day2_pct_chg=2.14,reasons=['测试信号：满足价格条件','模拟数据，仅用于页面验收'])
         for i,(n,st,pr,pc) in enumerate([('平安银行','triggered',12.96,3.84),('万科Ａ','candidate',8.42,-1.62),('中兴通讯','tail_ready',38.25,2.14),('长安汽车','invalid',13.56,0)])]
watch = dict(items=items,counts=dict(candidate=1,triggered=1,tail_ready=1,invalid=1),
             quote_datetime='2026-10-29 14:56:03',scanned_symbols=1256,universe='all')
positions = dict(positions=[dict(symbol='000001.SZ',name='平安银行',entry_date='2026-10-27',entry_price=12.1,
                               current_price=12.96,quantity=1000,market_value=12960,pnl=860,pnl_pct=.071,source='manual')],
                 closed_positions=[],totals=dict(total_pnl=860,total_return=.00086,market_value=12960,cash_available=987040))
curve=[dict(trade_date=f'2026-01-{i+1:02}',net_value=1+i*.006,total_value=1000000+i*6000,drawdown=-.01*(i%4)) for i in range(24)]
result=dict(id=42,config=dict(strategy_name='divergence_tactic',universe='selected',symbols=['000001.SZ'],execution_mode='minute',start_date='2026-01-01',end_date='2026-01-24'),
            metrics=dict(cumulative_return=.138,annual_return=None,max_drawdown=-.03,sharpe=1.36,trade_count=12,order_count=24,win_rate=.58,final_value=1138000),
            equity_curve=curve,trades=[],monthly_returns=[dict(month='2026-01',return_=.138)])
result['monthly_returns']=[{'month':'2026-01','return':.138},{'month':'2026-02','return':-.035}]
requests=[]
failure={'watch':False}
def handle(route):
    path=route.request.url.split('8877')[-1].split('?')[0]
    if route.request.method=='POST': requests.append((path,route.request.post_data_json))
    if path=='/api/health': data={'ok':True}
    elif path=='/api/strategies': data={'strategies':[dict(name='divergence_tactic',label='分歧流2',params=params),dict(name='moving_average',label='双均线',params={})]}
    elif path=='/api/candidate-pool': data={'candidates':[]}
    elif path=='/api/symbols': data={'symbols':[dict(symbol='000001.SZ',name='平安银行',rows=240)]}
    elif path=='/api/stocks/search': data={'stocks':[dict(symbol='000001.SZ',name='平安银行',rows=240)]}
    elif path=='/api/positions': data=positions
    elif path=='/api/realtime/signal-engine':
        if failure['watch']:
            route.fulfill(status=503,json={'error':'测试：行情连接暂不可用'}); return
        data=watch
    elif path.startswith('/api/market-data/'):
        data={'data':[dict(trade_date=f'2026-01-{i+1:02}',trade_time=f'2026-10-29 09:{31+i:02}:00',open=12+i*.02,close=12.03+i*.02,high=12.1+i*.02,low=11.98+i*.02,volume=1200+i*100,pct_chg=(-1 if i%3==0 else 1)*.2) for i in range(24)]}
    elif path=='/api/backtests': data=result
    elif path=='/api/strategy-signals': data={'strategy_name':'divergence_tactic','signals':[dict(items[0],signal_date='2026-10-29')],'scanned_symbols':100,'start_date':'2026-10-01','end_date':'2026-10-29'}
    else: route.fulfill(status=404,json={'error':path});return
    route.fulfill(json=data)

with sync_playwright() as p:
    browser=p.chromium.launch(headless=True, channel='msedge')
    page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.route('**/api/**',handle)
    page.goto('http://127.0.0.1:8877/?dev',wait_until='networkidle')
    page.wait_for_selector('#watchRows tr[data-key]',state='attached')
    page.screenshot(path=str(OUT/'overview-desktop.png'),full_page=True)
    assert page.locator('main>.view:visible').count()==1
    page.locator('nav a[href="#watch"]').click()
    page.locator('#watchAutoRefresh').uncheck()
    assert page.locator('#watchRows tr:first-child td').count()==8
    page.evaluate("data=>{ window.savedRow=$('watchRows').firstElementChild; window.savedCell=savedRow.cells[1]; state.watchlist[0].price+=.01; renderWatchlist(data); }", watch)
    assert page.evaluate("window.savedRow===$('watchRows').firstElementChild && window.savedCell===savedRow.cells[1]")
    assert '+3.84%' in page.locator('#watchRows tr:first-child').inner_text()
    widths=page.locator('#watchRows tr:first-child td').evaluate_all('(cells)=>cells.map(c=>c.getBoundingClientRect().width)')
    assert widths[0]==68 and widths[2:]==[80,90,108,84,64,72],widths
    page.locator('#watchRows tr:first-child').click()
    assert page.locator('#detailDrawer').is_visible()
    page.locator('#detailKline').click()
    page.wait_for_selector('#klineChart canvas')
    first_chart=page.evaluate("echarts.getInstanceByDom($('klineChart')).id")
    page.select_option('#klinePeriod','daily')
    page.wait_for_timeout(450)
    assert page.evaluate("echarts.getInstanceByDom($('klineChart')).id")==first_chart
    page.keyboard.press('Escape');page.wait_for_timeout(250)
    assert page.locator('#detailDrawer').is_visible()
    page.keyboard.press('Escape');page.wait_for_timeout(250)
    page.set_viewport_size({'width':1180,'height':900})
    page.screenshot(path=str(OUT/'watch-1180.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    page.wait_for_timeout(200)
    assert page.locator('#watchCards').is_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(OUT/'watch-mobile.png'),full_page=True)
    page.set_viewport_size({'width':1440,'height':1000})
    page.locator('nav a[href="#lab"]').click()
    page.locator('#paramsOpen').click()
    page.locator('#initialCash').fill('2000000')
    assert page.locator('#configDirty').is_visible()
    page.wait_for_timeout(320)
    page.screenshot(path=str(OUT/'research-parameters.png'),full_page=True)
    page.locator('#runBtn').click()
    page.wait_for_function("location.hash === '#result'")
    page.wait_for_selector('#equityChart canvas')
    assert requests[-1][0]=='/api/backtests'
    assert requests[-1][1]['initial_cash']==2000000
    assert requests[-1][1]['params']['entry_min_open_gap_pct_chg']==1.55
    assert page.locator('#metrics .metric').count()==4
    assert '—' in page.locator('#metrics').inner_text()
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT/'report-desktop.png'),full_page=True)
    page.locator('nav a[href="#portfolio"]').click()
    page.locator('[data-portfolio-tab=history]').click()
    assert page.locator('#positionHistory').is_visible()
    page.locator('[data-portfolio-tab=current]').click()
    page.locator('[data-toggle-manual]').click()
    page.locator('#positionAdd').click()
    assert page.locator('#positionSymbol').get_attribute('aria-invalid')=='true'
    page.emulate_media(forced_colors='active')
    page.locator('#positionSymbol').focus()
    assert page.locator('#positionSymbol').evaluate("n=>getComputedStyle(n).outlineStyle")=='solid'
    page.emulate_media(forced_colors='none',reduced_motion='reduce')
    page.locator('nav a[href="#watch"]').click()
    failure['watch']=True
    page.locator('#watchRefresh').click()
    page.wait_for_selector('#watchError:visible')
    assert page.locator('#watchRows tr[data-key]').count()==4
    failure['watch']=False
    page.locator('[data-retry=watch]').click()
    page.wait_for_selector('#watchError',state='hidden')
    # Startup failure remains recoverable instead of leaving a blank workspace.
    failed_page=browser.new_page()
    def startup_failure(route):
        if '/api/strategies' in route.request.url:
            route.fulfill(status=503,json={'error':'测试：策略加载失败'})
        else:
            handle(route)
    failed_page.route('**/api/**',startup_failure)
    failed_page.goto('http://127.0.0.1:8877/',wait_until='networkidle')
    failed_page.wait_for_selector('#workspaceError:visible')
    failed_page.close()
    page.emulate_media(reduced_motion='no-preference')
    timing=page.evaluate("""() => {
      const sample=Array.from({length:250},(_,i)=>({...state.watchlist[0],symbol:String(i).padStart(6,'0')+'.SZ'}));
      state.watchlist=sample; renderWatchlist({counts:{candidate:250}});
      const times=[];
      for(let i=0;i<7;i++) { sample[i].price+=.01;const start=performance.now();renderWatchlist({counts:{candidate:250}});times.push(performance.now()-start); }
      return times.sort((a,b)=>a-b)[3];
    }""")
    assert not errors,errors
    summary={'passed':True,'browser_errors':errors,'watch_column_widths':widths,'incremental_update_250_rows_median_ms':timing,'screenshots':str(OUT)}
    (OUT/'acceptance.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))
    browser.close()
