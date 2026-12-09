Monotonic Value Function Factorization
======================================

    - Paper link:  `QMIX <https://arxiv.org/abs/1803.11485>`_

Quick facts:
    - QMIX is an off-policy and value-based algorithm.
    - QMIX works only with discrete actions.

Background
----------

VDN allows us to derive decentralized policies from a centralized action-value function.
However, it has two major limitations that QMIX addresses:

1. The additive assumption is too restrictive.  VDN limits the representational capacity of the centralized value function by enforcing a simple sum of individual Q-values, rather than allowing a more flexible non-linear combination.

2. VDN cannot exploit additional information from the global state when available.


Both VDN and QMIX share the same objective: to extract decentralized policies from a centralized action-value function.
While VDN supports only **linear decomposition**, QMIX supports **complex, non-linear decompositions**.


The key idea of QMIX is that decentralized policies can be extracted from a centralized network, as long as a **consistency property** is satisfied.
Specifically, the global argmax over the centralized action-value function :math:`Q^{tot}` should be equivalent to performing individual argmax operations on each local value function :math:`Q_i`:

.. math::
   :nowrap:
   :label: eq-loss

   \begin{equation}
   \arg\max_{a} Q^{\text{tot}}(\mathbf{s}, \mathbf{o},\mathbf{a})
   =
   \begin{pmatrix}
   \arg\max_{a_1} Q_1(o_1, a_1) \\
   \vdots \\
   \arg\max_{a_n} Q_n(o_n, a_n)
   \end{pmatrix}
   \end{equation}


Our goal is to find a **mixing function** :math:`g` that satisfies :eq:`eq-loss`, such that:


.. math::
    Q^{\text{tot}}(\mathbf{s}, \mathbf{o},\mathbf{a}) = g(\mathbf{s}, Q_1(o_1, a_1;\theta), \dots,Q_n(o_n, a_n;\theta); \phi)

VDN already satisfies this property.

A **sufficient (but not necessary)** condition for a function :math:`g` to satisfy this property is to enforce **monotonicity** of :math:`Q^{tot}` with respect to :math:`Q_i`:

.. math::

   \frac{\partial Q^{\text{tot}}}{\partial Q_i} \ge 0, \quad \forall i \in \mathcal{I}

In general, for a neural network :math:`g(\cdot; \phi)` to be monotonic with respect to its inputs, using **non-negative** weights and monotonic activations is sufficient.
QMIX uses this property to design a monotonic mixing function.

To achieve this, QMIX uses three neural networks:

- **Individual action-value networks:** :math:`Q_i(o_i, a_i)`
- **A hypernetwork**, which takes the global state :math:`s` as input and generates a set of **non-negative weights** :math:`\phi`. These weights parameterize the mixing network.
- **A mixing network**, whose parameters are produced by the hypernetwork, takes the individual Q-values as input and outputs the centralized value :math:`Q^{tot}`.


.. image:: ../_static/qmix_network.png
   :alt: Architecture diagram
   :width: 700px
   :align: center



Finally, the networks are trained by minimizing the following TD loss:

.. math::

    \left(r + \gamma (1- done) \max_{\mathbf{a'}} Q^{tot}(\mathbf{s'},\mathbf{o'},\mathbf{a'}; \theta^-, \phi^-) - Q^{tot}(\mathbf{s},\mathbf{o},\mathbf{a}; \theta, \phi)\right)^2




Pseudocode
----------

.. image:: ../_static/qmix_algorithm.svg
   :alt: Architecture diagram
   :width: 100%
   :align: center


Implementations
---------------

We implemented three variants of QMIX:

- ``qmix.py``: QMIX with a single environment and MLP neural networks.
- ``qmix_multienvs.py``: QMIX with parallel environments and MLP neural networks.
- ``qmix_lstm.py``: QMIX with a single environment and recurrent neural networks.

Additional details:

- **Replay buffer**: The replay buffer stores **episodes** instead of individual transitions. Therefore, we sample **batches of episodes** rather than batches of transitions. Each episode is stored as a dictionary with the following keys: ``{"obs": [], "actions": [], "reward": [], "states": [], "done": [], "avail_actions": []}``. Observations, states and available-action masks include the final timestep, so next-step data is obtained by shifting these arrays rather than storing duplicate ``next_obs`` and ``next_states`` fields. We need to store ``avail_actions`` to correctly compute TD targets, since the TD update requires the value of the best available next action.

- **Parallel environments**: Parallel environments are less critical for off-policy algorithms than for on-policy settings, since training samples are drawn from a replay buffer. To maintain a consistent number of network updates, we perform **multiple epochs per training step**, configurable with the ``n_epochs`` argument.

- **RNN training** : We use **Truncated Backpropagation Through Time (TBPTT)** to train the RNN network. You can set the length of the sequence using ``tbptt``.

Logging
-------

We record the following metrics:

- **rollout/ep_reward** : Mean episode reward during environment rollouts.
- **rollout/ep_length** : Mean episode length during rollouts.
- **rollout/epsilon** : Current exploration epsilon.
- **rollout/battle_won** (SMAC-family environments only): Fraction of battles won by the agents.
- **train/loss** : Training loss at the current optimization step.
- **train/grads** : Magnitude of gradients of the utility and mixing networks.
- **eval/ep_reward** : Mean episode reward during evaluation.
- **eval/ep_length** : Mean episode length during evaluation.
- **eval/battle_won** (SMAC-family environments only): Fraction of battles won during evaluation episodes.

Documentation
-------------

.. py:class:: cleanmarl.qmix.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, buffer_size=5000, total_timesteps=1000000, gamma=0.99, train_freq=1, optimizer="Adam", learning_rate=0.0005, batch_size=10, start_e=1, end_e=0.025, exploration_fraction=0.05, hidden_dim=64, hyper_dim=64, num_layers=1, target_network_update_freq=1, polyak=0.01, normalize_reward=False, clip_gradients=-1, log_every=10, eval_steps=50, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, minibatch_size=6, work_dir="runs", save_model=False, exp_name="v1")

    :param env_type: Type of environment: ``smaclite``, ``pz`` for PettingZoo, ``lbf`` for Level-Based Foraging, ``rware``, ``smac`` or ``smacv2``.
    :type env_type: str

    :param env_name: Name of the environment (``3m``, ``simple_spread_v3``, ``Foraging-2s-10x10-4p-2f-v3`` ...).
    :type env_name: str

    :param env_family: Environment family when using PettingZoo (``sisl``, ``mpe``, etc.).
    :type env_family: str

    :param agent_ids: Include agent IDs (one-hot vector) in observations.
    :type agent_ids: bool

    :param buffer_size: Number of episodes in the replay buffer.
    :type buffer_size: int

    :param total_timesteps: Total steps in the environment during training.
    :type total_timesteps: int

    :param gamma: Discount factor.
    :type gamma: float

    :param train_freq: Train the networks every ``train_freq`` episodes.
    :type train_freq: int

    :param optimizer: The optimizer.
    :type optimizer: str

    :param learning_rate: Learning rate.
    :type learning_rate: float

    :param batch_size: Number of episodes sampled from the replay buffer.
    :type batch_size: int

    :param start_e: The starting value of epsilon, for exploration.
    :type start_e: float

    :param end_e: The end value of epsilon, for exploration.
    :type end_e: float

    :param exploration_fraction: Fraction of ``total_timesteps`` over which epsilon decays from ``start_e`` to ``end_e``.
    :type exploration_fraction: float

    :param hidden_dim: Hidden dimension of :math:`Q_i`:.
    :type hidden_dim: int

    :param hyper_dim: Hidden dimension of the hyper-network.
    :type hyper_dim: int

    :param num_layers: Number of layers.
    :type num_layers: int

    :param target_network_update_freq: Update the target networks every ``target_network_update_freq`` episodes.
    :type target_network_update_freq: int

    :param polyak: Polyak coefficient when using polyak averaging for target network update.
    :type polyak: float

    :param normalize_reward: Normalize the rewards if True.
    :type normalize_reward: bool

    :param clip_gradients: Clip the gradient norm at this value if positive; disable clipping otherwise.
    :type clip_gradients: float

    :param log_every: Number of completed episodes to accumulate before logging rollout statistics.
    :type log_every: int

    :param eval_steps: Evaluate the policy every ``eval_steps`` episodes.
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


.. py:class:: cleanmarl.qmix_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", num_envs=4, agent_ids=True, buffer_size=5000, total_timesteps=1000000, gamma=0.99, train_freq=2, optimizer="Adam", learning_rate=0.0005, batch_size=32, start_e=1, end_e=0.025, exploration_fraction=0.25, hidden_dim=64, hyper_dim=64, num_layers=1, target_network_update_freq=1, polyak=0.005, clip_gradients=-1, n_epochs=2, normalize_reward=False, log_every=10, eval_steps=50, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, minibatch_size=6, work_dir="runs", save_model=True, exp_name="v1")

    :param num_envs: Number of parallel environments.
    :type num_envs: int

    :param n_epochs: Number of batches sampled in one update.
    :type n_epochs: int

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool

    :param train_freq: Train the networks every ``train_freq`` rounds of ``num_envs`` episodes.
    :type train_freq: int

    :param target_network_update_freq: Update the target networks every ``target_network_update_freq`` rounds of ``num_envs`` episodes.
    :type target_network_update_freq: int

    :param log_every: Log rollout statistics every ``log_every`` rounds of ``num_envs`` episodes.
    :type log_every: int

    :param eval_steps: Evaluate the policy every ``eval_steps`` rounds of ``num_envs`` episodes.
    :type eval_steps: int


.. py:class:: cleanmarl.qmix_lstm.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, buffer_size=5000, total_timesteps=1000000, gamma=0.99, train_freq=1, optimizer="Adam", learning_rate=0.0008, batch_size=3, start_e=1, end_e=0.05, exploration_fraction=0.05, hidden_dim=32, hyper_dim=32, target_network_update_freq=1, polyak=0.005, normalize_reward=False, clip_gradients=-1, tbptt=10, log_every=10, eval_steps=50, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, work_dir="runs", save_model=False, exp_name="v1")

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int
