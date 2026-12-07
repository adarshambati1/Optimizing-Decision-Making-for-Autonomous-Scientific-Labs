**Project Goal**

We model an autonomous materials science lab as a POMDP. Under this framework, we benchmark the performance of different decision-making algorithms with respect to maximizing net utility.

To model an autonomous lab, we give a lab a set of candidate materials from some family of materials (drawn from one of four datasets collected by Liang et al. in 2021\) and task it with finding a candidate which is in the 95th percentile with respect to some desired target property. At each decision point, our lab chooses one of the following actions. It can commit its top choice of candidate material to production (yielding a payoff of 0.9 if this is a 95th percentile candidate, and \-0.1 otherwise), it can abort its research trajectory (yielding a payoff of 0), or it can choose another candidate material to conduct an experiment on (yielding a payoff of \-0.01 to represent experimental costs).

Each lab is driven by an agent, which implements one form of decision-making algorithm. To make each agent’s results comparable, we give each agent the same sets of candidate materials, and control our added experimental noise using paired random seeds. Our goal is to determine which agents perform best, and to explore how different agents choose to drive their labs and how this yields better or worse average utility scores. This project is motivated by the increasing proliferation of autonomous labs, which makes the quality of the control algorithms that they use more important. 

**Repo Layout**

* src/autolab/  
  * sim/ \- code for the simulator  
  * agents/ \- code for decision making algorithms  
  * analysis/ \- helper functions for analysis results and making test plots  
  * studies/ \- experimental scripts for testing agent properties.   
  * tuning.py \- for testing MCTS parameters  
  * paths.py \- defines paths to data/ and results/  
* experiments/ \- defines how we test and run research trajectories  
* results/ \- outputs per each study  
* tests/ \- test suite for simulators, planners, model estimation  
* sunsetted\_models/ \- archived code from approaches that we cut from final comparison  
* data/ \- the four datasets (P3HT/CNT, Perovskite, Crossed barrel, AgNP)  
* scripts/ \- runner for rerunning the whole project  
* paper\_figures/ \- code for generating the figures included in the project write-up