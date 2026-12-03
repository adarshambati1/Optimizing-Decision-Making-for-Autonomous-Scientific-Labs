"""autolab: decision making for autonomous scientific labs (CS 238 final project).

    autolab.sim        the POMDP simulator: datasets, GP belief, the lab task, the episode runner
    autolab.agents     every decision maker: baselines, MCTS, value-of-information rule,
                       learned gate, LLM agent, online planners, offline solvers, offline RL,
                       exploration strategies; registry.make_policy builds any of them by name
    autolab.analysis   parallel campaign runner, paired statistics, plot style
    autolab.tuning     the cross-entropy method used to tune MCTS
    autolab.paths      where data/ and results/ live
"""
