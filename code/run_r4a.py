import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R
POL=['none','rtd','artd','wartd','ravenI','ravenS','ravenP']
R.run_budgets('budget_default', {}, 300, 31000000, [1,2,3,4,6,8,12], POL)
for tag,kw in [('delay_default_2',dict(decision_delay=2.)),('delay_default_5',dict(decision_delay=5.)),('delay_default_10',dict(decision_delay=10.))]:
    R.run_config(tag, kw, 150, 31000000, policies=['none','wartd','artd','ravenI','ravenS'])
