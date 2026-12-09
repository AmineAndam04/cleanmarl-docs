Counterfactual Multi-Agent
==========================

    - Paper link:  `COMA <https://arxiv.org/abs/1705.08926>`_

Quick facts:
    - COMA is an on-policy actor-critic algorithm.
    - COMA uses a centralized critic with decentralized actors.


Background
----------


A straightforward adaptation of single-agent actor-critic algorithms to multi-agent RL would be to have, for each agent, an independent actor :math:`\pi_i(a_i| o_i; \theta)` and an independent critic :math:`Q_i(o_i,a_i;\phi)`, and use the following losses:

.. math::

    \mathcal{L}^{actor}_i(\theta) = - A(o_i,a_i;\phi) \log(\pi_i(a_i| o_i; \theta))

.. math::

    \mathcal{L}^{critic}_i(\phi) = (y - Q_i(o_i,a_i;\phi))^2


The two main ideas of COMA are:

1. Use only one centralized critic  :math:`Q(\mathbf{s}, \mathbf{o},\mathbf{a})`
2. Replace the standard advantage :math:`A(o_i,a_i)` with an individual *counterfactual advantage* that compares the action-value of an agent's action :math:`a_i` to the expected action-value if the agent had selected other actions, while other agents' actions remain fixed.

Concretely, the counterfactual advantage for each agent :math:`i \in \mathcal{I}` is computed as:

.. math::
        A_i(\mathbf{s}, \mathbf{o},\mathbf{a}) = Q(\mathbf{s}, \mathbf{o},\mathbf{a}) - \sum_{a'_i} \pi_i(a'_i|o_i) Q(\mathbf{s}, \mathbf{o},(\mathbf{a}_{-i},a'_i))


Implementation-wise, the centralized Q-network takes as input the global state :math:`s`, the agent's observation :math:`o_i`, and the other :math:`n-1` agents' actions :math:`\mathbf{a}_{-i}`. The output of the network has the same size as the action space, giving a value for each possible action :math:`a_i`. This architecture allows easy computation of the counterfactual advantage.

.. image:: ../_static/coma_network.png
   :alt: Architecture diagram
   :width: 700px
   :align: center


Pseudocode
----------

.. image:: ../_static/coma_algorithm.svg
   :alt: Architecture diagram
   :width: 100%
   :align: center


Implementations
---------------

We implemented four variants of COMA:

- ``coma.py``: COMA with a single environment and MLP neural networks.
- ``coma_multienvs.py``: COMA with parallel environments and MLP neural networks.
- ``coma_lstm.py``: COMA with a single environment and recurrent neural networks.
- ``coma_lstm_multienvs.py``: COMA with parallel environments and recurrent neural networks.

Additional details:

- **Rollout buffer**: We store episodes rather than transitions ``{"obs": [],"actions":[],"reward":[],"states":[],"avail_actions":[],"values":[]}``. Storing ``avail_actions`` is important to compute the correct critic and actor losses.
- **Parallel environment**: We run ``batch_size`` environments in parallel.
- **Parallel environments with RNNs**: When using multiple environments in parallel, some episodes may complete before others. We track *alive environments* at each timestep using ``get_env_mask()``. The recurrent states retain their full environment and agent dimensions when episodes finish.
- **RNN training** : We use truncated backpropagation through time (TBPTT) to train the RNN network. You can set the length of the sequence using ``tbptt``.
- **TD(λ) return**: We use the recursive formula from `Reconciling λ-Returns with Experience Replay (Equation 3) <https://arxiv.org/pdf/1810.09967>`_ . We start with :math:`R^{\lambda}_T = 0`

.. math::

   \begin{align}
   R^{\lambda}_t &= R^{(1)}_t + \gamma \lambda \Big[ R^{\lambda}_{t+1} - V_{t+1} \Big] \\
   &= r_t + \gamma  \Big[ \lambda R^{\lambda}_{t+1} + (1-\lambda) V_{t+1} \Big]
   \end{align}

Here, the next value is zero at the end of the episode. For COMA, :math:`V_{t+1}` denotes the target critic's value of the next collected action.

- **Exploration**: We use the exploration strategy suggested in the COMA paper.  :math:`ε` is linearly annealed across a number of training updates.

.. math::

    \pi(a_i) = (1 - \varepsilon) \, \text{softmax}(z_i) + \frac{\varepsilon}{|\mathcal{A}_i|}.

Logging
-------

We record the following metrics:

- **rollout/ep_reward** : Mean episode reward during environment rollout.
- **rollout/ep_length** : Mean episode length during rollout.
- **rollout/battle_won** (SMAC-family environments only): Fraction of battles won by the agents.
- **train/critic_loss** : The critic loss at the current optimization step.
- **train/actor_loss** : The actor loss at the current optimization step.
- **train/entropy** : The average entropy per agent at the current optimization step.
- **train/ac_gradients** : Magnitude of gradients of the actor network.
- **train/cr_gradients** : Magnitude of gradients of the critic network.
- **eval/ep_reward** : Mean episode reward during evaluation.
- **eval/ep_length** : Mean episode length during evaluation.
- **eval/battle_won** (SMAC-family environments only): Fraction of battles won during evaluation episodes.


Documentation
-------------

.. py:class:: cleanmarl.coma.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=3, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=128, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0005, learning_rate_critic=0.0005, total_timesteps=1000000, gamma=0.99, td_lambda=0.8, normalize_reward=False, normalize_advantage=True, target_network_update_freq=1, polyak=0.005, entropy_coef=0.001, use_tdlamda=True, nsteps=1, start_e=0.5, end_e=0.002, exploration_fraction=750, clip_gradients=-1, log_every=10, eval_steps=10, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, minibatch_size=64, work_dir="runs", save_model=False, exp_name="v1")

    :param env_type: Type of environment: ``smaclite``, ``pz`` for PettingZoo, ``lbf`` for Level-Based Foraging, ``rware``, ``smac`` or ``smacv2``.
    :type env_type: str

    :param env_name: Name of the environment (``3m``, ``simple_spread_v3``, ``Foraging-2s-10x10-4p-2f-v3`` ...).
    :type env_name: str

    :param env_family: Environment family when using PettingZoo (``sisl``, ``mpe``, etc.).
    :type env_family: str

    :param agent_ids: Include agent IDs (one-hot vector) in observations.
    :type agent_ids: bool

    :param batch_size: Number of episodes to collect in each rollout; also the number of training environments in parallel variants.
    :type batch_size: int

    :param actor_hidden_dim: Hidden dimension of the actor network.
    :type actor_hidden_dim: int

    :param actor_num_layers: Number of hidden layers of the actor network.
    :type actor_num_layers: int

    :param critic_hidden_dim: Hidden dimension of the critic network.
    :type critic_hidden_dim: int

    :param critic_num_layers: Number of hidden layers of the critic network.
    :type critic_num_layers: int

    :param optimizer: The optimizer.
    :type optimizer: str

    :param learning_rate_actor: Learning rate for the actor.
    :type learning_rate_actor: float

    :param learning_rate_critic: Learning rate for the critic.
    :type learning_rate_critic: float

    :param total_timesteps: Total steps in the environment during training.
    :type total_timesteps: int

    :param gamma: Discount factor.
    :type gamma: float

    :param use_tdlamda: Whether to use TD(λ) as a target for the critic. If False, n-step returns (``n=nsteps``) are used instead.
    :type use_tdlamda: bool

    :param td_lambda: TD(λ) parameter.
    :type td_lambda: float

    :param nsteps: Number of steps when using n-step returns as a target for the critic.
    :type nsteps: int

    :param normalize_reward: Normalize the rewards if True.
    :type normalize_reward: bool

    :param normalize_advantage: Normalize the advantage if True.
    :type normalize_advantage: bool

    :param target_network_update_freq: Update the target networks every ``target_network_update_freq`` training updates.
    :type target_network_update_freq: int

    :param polyak: Polyak coefficient when using polyak averaging for target network update.
    :type polyak: float

    :param entropy_coef: Entropy coefficient used to encourage exploration.
    :type entropy_coef: float

    :param start_e: The starting value of epsilon. See *Architecture & Training* in COMA’s paper (Sec. 5).
    :type start_e: float

    :param end_e: The end value of epsilon. See *Architecture & Training* in COMA’s paper (Sec. 5).
    :type end_e: float

    :param exploration_fraction: Number of training updates over which epsilon decays from ``start_e`` to ``end_e``.
    :type exploration_fraction: float

    :param clip_gradients: Clip the gradient norm at this value if positive; disable clipping otherwise.
    :type clip_gradients: float

    :param log_every: Number of completed episodes to accumulate before logging rollout statistics.
    :type log_every: int

    :param eval_steps: Evaluate the policy every ``eval_steps`` training updates.
    :type eval_steps: int

    :param num_eval_ep: Number of evaluation episodes.
    :type num_eval_ep: int

    :param use_wnb: Logging to Weights & Biases if True.
    :type use_wnb: bool

    :param wnb_project: Weights & Biases project name.
    :type wnb_project: str

    :param wnb_entity: Weights & Biases entity name.
    :type wnb_entity: str

    :param device: Device (``cpu``, ``cuda`` or ``mps``).
    :type device: str

    :param seed: Random seed.
    :type seed: int

    :param normalize_obs: Normalize observations and global states if True.
    :type normalize_obs: bool

    :param max_episode_steps: Maximum number of steps per episode.
    :type max_episode_steps: int

    :param minibatch_size: Number of transitions processed at once within a sampled batch; gradients accumulate before the optimizer step.
    :type minibatch_size: int

    :param work_dir: Folder for logs and saved models.
    :type work_dir: str

    :param save_model: Save the final network weights, enabled normalization statistics and arguments if True.
    :type save_model: bool

    :param exp_name: Experiment name used for logging.
    :type exp_name: str


.. py:class:: cleanmarl.coma_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=3, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=128, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0005, learning_rate_critic=0.0005, total_timesteps=1000000, gamma=0.99, td_lambda=0.8, normalize_reward=False, normalize_advantage=True, target_network_update_freq=1, polyak=0.005, entropy_coef=0.001, use_tdlamda=True, nsteps=1, start_e=0.5, end_e=0.002, exploration_fraction=750, clip_gradients=-1, log_every=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, minibatch_size=64, work_dir="runs", save_model=False, exp_name="v1")

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool


.. py:class:: cleanmarl.coma_lstm.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=5, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=128, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0005, learning_rate_critic=0.0005, total_timesteps=1000000, gamma=0.99, td_lambda=0.8, normalize_reward=False, normalize_advantage=True, target_network_update_freq=1, polyak=0.005, eval_steps=10, use_tdlamda=True, nsteps=1, start_e=0.5, end_e=0.002, exploration_fraction=750, clip_gradients=-1, tbptt=10, log_every=10, num_eval_ep=10, entropy_coef=0.001, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, work_dir="runs", save_model=False, exp_name="v1")

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int


.. py:class:: cleanmarl.coma_lstm_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=3, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=128, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0005, learning_rate_critic=0.0005, total_timesteps=1000000, gamma=0.99, td_lambda=0.8, normalize_reward=False, normalize_advantage=True, target_network_update_freq=1, polyak=0.005, entropy_coef=0.001, use_tdlamda=True, nsteps=1, start_e=0.5, end_e=0.002, exploration_fraction=750, clip_gradients=-1, tbptt=10, log_every=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, work_dir="runs", save_model=False, exp_name="v1")

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool
