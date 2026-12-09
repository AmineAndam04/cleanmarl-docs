CleanMARL
=========


CleanMARL is a collection of single-file implementations of Deep Multi-Agent Reinforcement Learning algorithms. We provide standalone and easy-to-follow implementations of state-of-the-art algorithms. For now, we only provide implementations of online algorithms. For each algorithm, we offer multiple implementation variants to test different patterns commonly found in the literature.

Algorithms
----------

Currently, we implement the following algorithms:

    - **VDN**: Value-Decomposition Networks For Cooperative Multi-Agent Learning
    - **QMIX**: Monotonic Value Function Factorization
    - **COMA**: Counterfactual Multi-Agent
    - **MADDPG**: Multi-Agent Deep Deterministic Policy Gradient
    - **FACMAC**: Factored Multi-Agent Centralised Policy Gradients
    - **IPPO**: Independent Proximal Policy Optimization
    - **MAPPO**: Multi-Agent Proximal Policy Optimization

Implementations
---------------

We mainly focus on implementing the following variants:

    - Single environment + MLP networks
    - Multiple environments + MLP networks
    - Single environment + RNN networks
    - Multiple environments + RNN networks
    - Continuous actions + MLP networks (MADDPG, FACMAC, IPPO and MAPPO)

A detailed discussion of these variants, as well as other design choices, is provided in the :doc:`design` section.

Environments
------------

We use `MARLBench <https://github.com/AmineAndam04/marlbench>`_ for environments. CleanMARL currently supports the following environments:

- **SMAClite**
- **PettingZoo**
- **Level-Based Foraging**
- **Multi-Robot Warehouse**
- **SMAC**
- **SMACv2**
- **MaMuJoCo** (continuous-action scripts)

Other environments can be added through MARLBench and the relevant script's ``make_env`` function.
