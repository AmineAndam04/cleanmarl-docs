Independent Proximal Policy Optimization
========================================

    - Paper link:  `IPPO <https://arxiv.org/abs/2011.09533>`_

Quick facts:
    - IPPO has each agent implement PPO using its local observations and actions.

Background
----------


Independent PPO is a straightforward extension of PPO to multi-agent RL. In IPPO, each agent has its own actor and critic that condition on local observations :math:`o_i`. Agents share the weights.

For each agent :math:`i`, we maximize the following objective to train its actor:

.. math::

   L_i(\theta) =
     \min\!\left(
       \frac{\pi(a_i^t \mid o_i^t;\theta)}{\pi(a_i^t \mid o_i^t;\theta_{\text{old}})}\, A_i^t,\;
       \operatorname{clip}\!\left(\frac{\pi(a_i^t \mid o_i^t;\theta)}{\pi(a_i^t \mid o_i^t;\theta_{\text{old}})},\,1-\varepsilon,\,1+\varepsilon\right) A_i^t
     \right)

with :math:`A_i^t` estimated using :math:`V_i(o_i;\phi)`.

For the critics, we minimize the squared error:

.. math::

    (y_i - V_i(o_i;\phi))^2


where :math:`y_i` can be any TD target.


.. image:: ../_static/ippo_network.png
   :alt: Architecture diagram
   :width: 500px
   :align: center

Pseudocode
----------
.. image:: ../_static/ippo_algorithm.svg
   :alt: Architecture diagram
   :width: 100%
   :align: center


Implementations
---------------

We implemented five variants of IPPO:

- ``ippo.py``: IPPO with a single environment and MLP neural networks.
- ``ippo_multienvs.py``: IPPO with parallel environments and MLP neural networks.
- ``ippo_lstm.py``: IPPO with a single environment and recurrent neural networks.
- ``ippo_lstm_multienvs.py``: IPPO with parallel environments and recurrent neural networks.
- ``ippo_continuous.py``: IPPO with continuous actions, parallel environments and MLP neural networks.

Additional details:

- **Rollout buffer**: We store episodes ``{"obs": [],"actions":[],"reward":[],"log_prob":[],"values":[],"avail_actions":[]}``. Storing ``avail_actions`` is important to compute the correct actor loss for discrete actions.
- **Parallel environment**: We run ``n_episodes`` environments in parallel.
- **Parallel environments with RNNs**: When using multiple environments in parallel, some episodes may complete before others. We track *alive environments* at each timestep using ``get_env_mask()``. The recurrent states retain their full environment and agent dimensions when episodes finish.
- **TD(λ) return**: We use the recursive formula from `Reconciling λ-Returns with Experience Replay (Equation 3) <https://arxiv.org/pdf/1810.09967>`_ . We start with :math:`R^{\lambda}_T = 0`

.. math::

   \begin{align}
   R^{\lambda}_t &= R^{(1)}_t + \gamma \lambda \Big[ R^{\lambda}_{t+1} - V_{t+1} \Big] \\
   &= r_t + \gamma  \Big[ \lambda R^{\lambda}_{t+1} + (1-\lambda) V_{t+1} \Big]
   \end{align}

Here, the next value is zero at the end of the episode. The advantages are computed by subtracting the collected value estimates from these returns.

- **Advantages**: We don't directly estimate the advantages using GAE; instead, we use the TD(λ) return by exploiting the following formula, which can be found on `page 47 in David Silver's lecture 4 <https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-4-model-free-prediction-.pdf>`_

.. math::

  A(s_t,a_t) = R^{\lambda}_t -V(s_t)

- **RNN training** : We use **Truncated Back-Propagation Through Time (TBPTT)** to train the RNN network. You can set the length of the sequence using ``tbptt``.

Logging
-------

We record the following metrics:

- **rollout/ep_reward** : Mean episode reward during environment rollout.
- **rollout/ep_length** : Mean episode length during rollout.
- **rollout/battle_won** (SMAC-family environments only): Fraction of battles won by the agents.
- **train/critic_loss** : The critic loss at the current optimization step.
- **train/actor_loss** : The actor loss at the current optimization step.
- **train/entropy** : The average entropy per agent at the current optimization step.
- **train/kl_divergence** : The average KL divergence per agent at the current optimization step.
- **train/clipped_ratios** : The ratio of clipped policies at the current optimization step.
- **train/ac_gradients** : Magnitude of gradients of the actor network.
- **train/cr_gradients** : Magnitude of gradients of the critic network.
- **eval/ep_reward** : Mean episode reward during evaluation.
- **eval/ep_length** : Mean episode length during evaluation.
- **eval/battle_won** (SMAC-family environments only): Fraction of battles won during evaluation episodes.


Documentation
-------------

.. py:class:: cleanmarl.ippo.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=64, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=32, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0008, learning_rate_critic=0.0008, total_timesteps=1000000, gamma=0.99, td_lambda=0.95, normalize_reward=False, normalize_advantage=False, normalize_return=False, ppo_clip=0.2, entropy_coef=0.001, epochs=3, clip_gradients=-1, log_every=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, n_episodes=3, work_dir="runs", save_model=False, exp_name="v1")

    :param env_type: Type of environment: ``smaclite``, ``pz`` for PettingZoo, ``lbf`` for Level-Based Foraging, ``rware``, ``smac`` or ``smacv2``.
    :type env_type: str

    :param env_name: Name of the environment (``3m``, ``simple_spread_v3``, ``Foraging-2s-10x10-4p-2f-v3`` ...).
    :type env_name: str

    :param env_family: Environment family when using PettingZoo (``sisl``, ``mpe``, etc.).
    :type env_family: str

    :param agent_ids: Include agent IDs (one-hot vector) in observations.
    :type agent_ids: bool

    :param batch_size: Minibatch size for PPO training.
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

    :param td_lambda: TD(λ) parameter.
    :type td_lambda: float

    :param normalize_reward: Normalize the rewards if True.
    :type normalize_reward: bool

    :param normalize_advantage: Normalize the advantage if True.
    :type normalize_advantage: bool

    :param normalize_return: Normalize the returns if True.
    :type normalize_return: bool

    :param ppo_clip: PPO clipping factor.
    :type ppo_clip: float

    :param entropy_coef: Entropy coefficient.
    :type entropy_coef: float

    :param epochs: Number of training epochs.
    :type epochs: int

    :param clip_gradients: Clip the gradient norm at this value if positive; disable clipping otherwise.
    :type clip_gradients: float

    :param log_every: Number of completed episodes to accumulate before logging rollout statistics.
    :type log_every: int

    :param eval_steps: Evaluate when the completed episode count is a multiple of ``eval_steps``, checked after each rollout.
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

    :param n_episodes: Number of episodes to collect in each rollout; also the number of training environments in parallel variants.
    :type n_episodes: int

    :param work_dir: Folder for logs and saved models.
    :type work_dir: str

    :param save_model: Save the final network weights, enabled normalization statistics and arguments if True.
    :type save_model: bool

    :param exp_name: Experiment name used for logging.
    :type exp_name: str


.. py:class:: cleanmarl.ippo_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, batch_size=64, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=32, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0008, learning_rate_critic=0.0008, total_timesteps=1000000, gamma=0.99, td_lambda=0.95, normalize_reward=False, normalize_advantage=False, normalize_return=False, ppo_clip=0.2, entropy_coef=0.001, epochs=3, clip_gradients=-1, log_every=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, n_episodes=3, work_dir="runs", save_model=False, exp_name="v1")

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool


.. py:class:: cleanmarl.ippo_lstm.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, actor_hidden_dim=32, critic_hidden_dim=32, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0008, learning_rate_critic=0.0008, total_timesteps=1000000, gamma=0.99, td_lambda=0.95, normalize_reward=False, normalize_advantage=False, normalize_return=False, log_every=10, ppo_clip=0.2, entropy_coef=0.001, epochs=3, clip_gradients=-1, tbptt=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, n_episodes=3, work_dir="runs", save_model=False, exp_name="v1")

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int


.. py:class:: cleanmarl.ippo_lstm_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, actor_hidden_dim=32, critic_hidden_dim=32, critic_num_layers=1, optimizer="Adam", learning_rate_actor=0.0008, learning_rate_critic=0.0008, total_timesteps=1000000, gamma=0.99, td_lambda=0.95, normalize_reward=False, normalize_advantage=False, normalize_return=False, log_every=10, ppo_clip=0.2, entropy_coef=0.001, epochs=3, clip_gradients=-1, tbptt=10, eval_steps=10, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, n_episodes=3, work_dir="runs", save_model=False, exp_name="v1")

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int


.. py:class:: cleanmarl.ippo_continuous.Args(env_type="pz", env_name="multiwalker_v9", env_family="sisl", use_subproc=True, agent_ids=True, normalize_obs=False, normalize_reward=False, max_episode_steps=150, actor_hidden_dim=64, actor_num_layers=1, critic_hidden_dim=64, critic_num_layers=1, total_timesteps=1000000, n_episodes=3, batch_size=64, optimizer="Adam", learning_rate_actor=0.003, learning_rate_critic=0.003, gamma=0.99, td_lambda=0.95, normalize_advantage=True, normalize_return=False, ppo_clip=0.2, entropy_coef=0.001, epochs=10, clip_gradients=-1, device="cpu", seed=1, work_dir="runs", save_model=False, exp_name="v1", log_every=10, eval_steps=10, num_eval_ep=2, use_wnb=False, wnb_project="", wnb_entity="")

    :param env_type: Type of environment: ``pz`` for PettingZoo or ``mamujoco`` for MaMuJoCo.
    :type env_type: str

    :param env_name: Name of the continuous-action environment (``multiwalker_v9``, ``Ant-p2x4``, etc.).
    :type env_name: str

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool
