# Parameter sweep: top 5 takeaways

- **Knowing when to stop matters more than how you plan:** every stopping agent beats the GP-EI baseline at nearly every setting, and the gap explodes as experiments get pricier (−1.52 vs −0.01 at cost 0.04).
- **The live planners are interchangeable:** MCTS, the one-step rule, forward search and sparse sampling are statistically tied almost everywhere, so the cheapest one (the one-step rule) is enough.
- **Agents fitted at the default settings break when conditions get harder:** the gap behind the live planners grows from 0.06 at the defaults to 0.12–0.37 under higher cost, noise, commit cost, a stricter spec or a bigger budget.
- **Frozen agents respond to cost in the wrong direction:** as commit cost rises, the planners run fewer experiments while the gates run more, and the frozen group's net utility drops from +0.29 to −0.08.
- **Extra modeling detail didn't pay off:** the planners that model outliers (MCTS, sparse sampling) never pull ahead of those that don't, even at a 30% outlier rate.
