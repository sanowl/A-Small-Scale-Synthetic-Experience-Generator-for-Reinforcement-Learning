"""synthex — A Small-Scale Synthetic-Experience Generator for Reinforcement Learning.

A self-contained reproduction of the "learning in imagination" idea (World Models,
the Dreamer series, DreamGym): learn a world model that manufactures cheap synthetic
training experience, then show an RL agent reaches competence with *fewer real
environment interactions* than a from-scratch baseline.

The package is organized around the four components in the spec:
  - ``synthex.envs``    the ground-truth (real) environment + measuring stick
  - ``synthex.models``  the learned world model (the synthetic environment)
  - ``synthex.agent``   a compact PPO agent, trained in imagination then transferred
  - ``synthex.experiments`` the harness that produces the headline comparison plot
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
