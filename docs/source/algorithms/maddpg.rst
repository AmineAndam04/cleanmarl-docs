Multi-Agent Deep Deterministic Policy Gradient
==============================================


    - Paper link:  `MADDPG <https://arxiv.org/abs/1706.02275>`_

Quick facts:
    - MADDPG is an off-policy actor-critic algorithm.
    - MADDPG uses a centralized critic with decentralized actors.
    - MADDPG supports continuous and discrete actions.
    - The MADDPG algorithm supports individual rewards and can be used in cooperative, competitive, and mixed settings. The current CleanMARL scripts use scalar shared rewards.

Background
----------


MADDPG is an extension of DDPG to multi-agent settings, using a centralized critic. The critic network takes as input the state information and all agents' actions :math:`Q(\mathbf{s},\mathbf{a};\phi)` and outputs a single value. When using individual rewards, separate centralized critics can be used: :math:`Q_i(\mathbf{s},\mathbf{a};\phi_i)`. Each agent has a deterministic policy :math:`\mu(o_i;\theta)`. For discrete actions, we use Gumbel-Softmax to compute gradients with respect to actions.


MADDPG is off-policy, therefore we store transitions while interacting with the environment and sample batches for training the actor and critic. Superscript :math:`b` indicates values sampled from the replay buffer.

To train the critic we minimize the squared TD error:

.. math::
    \left(r + \gamma Q(\mathbf{s'^b},\mu(o'^b_1;\theta^-), \dots , \mu(o'^b_n;\theta^-); \phi^-) - Q(\mathbf{s}^b,a^b_1, \dots , a^b_n; \phi)\right)^2


To better understand how to update the actor of agent :math:`i`, we can look at the following gradient:

.. math::

   \nabla_{\theta} \mu_i(o_i) \, \nabla_{a_i} Q(s, a^b_1, \dots,a_i =\mu_i(o_i), \dots , a^b_n)


When computing the gradient of agent :math:`i`, all the actions are from the replay buffer, except the :math:`i`-th action, which is replaced by the current policy.

.. image:: ../_static/maddpg_network.png
   :alt: Architecture diagram
   :width: 500px
   :align: center


Pseudocode
----------

.. image:: ../_static/maddpg_algorithm.svg
   :alt: Architecture diagram
   :width: 100%
   :align: center

Implementations
---------------

We implemented four variants of MADDPG:

- ``maddpg.py``: MADDPG with a single environment and MLP neural networks.
- ``maddpg_multienvs.py``: MADDPG with parallel environments and MLP neural networks.
- ``maddpg_lstm.py``: MADDPG with a single environment and recurrent neural networks.
- ``maddpg_continuous.py``: MADDPG with continuous actions, a single environment and MLP neural networks.

Additional details:

- **Replay buffer**: The replay buffer stores episodes instead of transitions; therefore, we sample a batch of episodes rather than a batch of transitions. Each episode is stored as ``{"obs": [],"actions":[],"reward":[],"states":[],"done":[],"avail_actions":[]}``. We store ``avail_actions`` to correctly compute target actions using the target actor.
- **Actions**: The standard and recurrent scripts use discrete actions. ``maddpg_continuous.py`` supports continuous actions through MARLBench's PettingZoo and MaMuJoCo interfaces.
- **Gumbel-Softmax**: We use PyTorch's ``torch.nn.functional.gumbel_softmax``. During episode collection and critic training, set ``hard=True``; during actor training, also set ``hard=True``.
- **Parallel environments**: Parallel environments are not as useful for off-policy algorithms as for on-policy settings as we sample from a replay buffer. In order to keep a comparable number of network updates, we train for multiple epochs in each training step by using the ``epochs`` argument.
- **RNN training** : We use truncated backpropagation through time (TBPTT) to train the RNN network. You can set the length of the sequence using ``tbptt``.

Logging
-------

We record the following metrics:

- **rollout/ep_reward** : Mean episode reward during environment rollouts.
- **rollout/ep_length** : Mean episode length during rollouts.
- **rollout/battle_won** (SMAC-family environments only): Fraction of battles won by the agents.
- **train/critic_loss** : The critic loss at the current optimization step.
- **train/actor_loss** : The actor loss at the current optimization step.
- **train/ac_gradients** : Magnitude of gradients of the actor network.
- **train/cr_gradients** : Magnitude of gradients of the critic network.
- **eval/ep_reward** : Mean episode reward during evaluation.
- **eval/ep_length** : Mean episode length during evaluation.
- **eval/battle_won** (SMAC-family environments only): Fraction of battles won during evaluation episodes.

Documentation
-------------

.. py:class:: cleanmarl.maddpg.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, gamma=0.99, buffer_size=5000, batch_size=10, normalize_reward=False, actor_hidden_dim=32, actor_num_layers=2, critic_hidden_dim=256, critic_num_layers=1, train_freq=1, optimizer="Adam", learning_rate_actor=0.0003, learning_rate_critic=0.0003, total_timesteps=1000000, target_network_update_freq=1, polyak=0.005, clip_gradients=-1, log_every=10, eval_steps=50, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, minibatch_size=6, work_dir="runs", save_model=False, exp_name="v1")

    :param env_type: Type of environment: ``smaclite``, ``pz`` for PettingZoo, ``lbf`` for Level-Based Foraging, ``rware``, ``smac`` or ``smacv2``.
    :type env_type: str

    :param env_name: Name of the environment (``3m``, ``simple_spread_v3``, etc.).
    :type env_name: str

    :param env_family: Environment family when using PettingZoo (``sisl``, ``mpe``, etc.).
    :type env_family: str

    :param agent_ids: Include agent IDs (one-hot vector) in observations.
    :type agent_ids: bool

    :param gamma: Discount factor for returns.
    :type gamma: float

    :param buffer_size: Number of episodes in the replay buffer.
    :type buffer_size: int

    :param batch_size: Number of episodes sampled from the replay buffer.
    :type batch_size: int

    :param normalize_reward: Normalize the rewards if True.
    :type normalize_reward: bool

    :param actor_hidden_dim: Hidden dimension of the actor network.
    :type actor_hidden_dim: int

    :param actor_num_layers: Number of hidden layers in the actor network.
    :type actor_num_layers: int

    :param critic_hidden_dim: Hidden dimension of the critic network.
    :type critic_hidden_dim: int

    :param critic_num_layers: Number of hidden layers in the critic network.
    :type critic_num_layers: int

    :param train_freq: Train the networks every ``train_freq`` episodes.
    :type train_freq: int

    :param optimizer: Optimizer for both actor and critic.
    :type optimizer: str

    :param learning_rate_actor: Learning rate for the actor network.
    :type learning_rate_actor: float

    :param learning_rate_critic: Learning rate for the critic network.
    :type learning_rate_critic: float

    :param total_timesteps: Total number of environment steps during training.
    :type total_timesteps: int

    :param target_network_update_freq: Update the target networks every ``target_network_update_freq`` episodes.
    :type target_network_update_freq: int

    :param polyak: Polyak coefficient for target network updates.
    :type polyak: float

    :param clip_gradients: Clip the gradient norm at this value if positive; disable clipping otherwise.
    :type clip_gradients: float

    :param log_every: Number of completed episodes to accumulate before logging rollout statistics.
    :type log_every: int

    :param eval_steps: Evaluate the policy every ``eval_steps`` episodes.
    :type eval_steps: int

    :param num_eval_ep: Number of evaluation episodes.
    :type num_eval_ep: int

    :param use_wnb: Enable logging to Weights & Biases if True.
    :type use_wnb: bool

    :param wnb_project: Weights & Biases project name.
    :type wnb_project: str

    :param wnb_entity: Weights & Biases entity name.
    :type wnb_entity: str

    :param device: Device (``cpu``, ``cuda`` or ``mps``).
    :type device: str

    :param seed: Random seed for reproducibility.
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


.. py:class:: cleanmarl.maddpg_multienvs.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, num_envs=4, gamma=0.99, buffer_size=5000, batch_size=10, normalize_reward=False, actor_hidden_dim=32, actor_num_layers=1, critic_hidden_dim=256, critic_num_layers=1, epochs=1, optimizer="Adam", learning_rate_actor=0.0003, learning_rate_critic=0.0003, total_timesteps=1000000, target_network_update_freq=1, polyak=0.005, clip_gradients=-1, log_every=10, eval_steps=50, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, use_subproc=True, normalize_obs=False, max_episode_steps=150, minibatch_size=64, work_dir="runs", save_model=False, exp_name="v1")

    :param num_envs: Number of parallel environments.
    :type num_envs: int

    :param epochs: Number of replay batches sampled after each round of parallel episodes.
    :type epochs: int

    :param use_subproc: Run each training environment in a separate process if True; run them sequentially otherwise.
    :type use_subproc: bool

    :param target_network_update_freq: Update the target networks every ``target_network_update_freq`` rounds of ``num_envs`` episodes.
    :type target_network_update_freq: int

    :param log_every: Log rollout statistics every ``log_every`` rounds of ``num_envs`` episodes.
    :type log_every: int

    :param eval_steps: Evaluate the policy every ``eval_steps`` rounds of ``num_envs`` episodes.
    :type eval_steps: int


.. py:class:: cleanmarl.maddpg_lstm.Args(env_type="smaclite", env_name="3m", env_family="mpe", agent_ids=True, gamma=0.99, buffer_size=5000, batch_size=10, normalize_reward=False, actor_hidden_dim=32, critic_hidden_dim=128, critic_num_layers=1, train_freq=1, optimizer="Adam", learning_rate_actor=0.0003, learning_rate_critic=0.0003, total_timesteps=1000000, target_network_update_freq=1, polyak=0.005, clip_gradients=-1, tbptt=10, log_every=10, eval_steps=50, num_eval_ep=5, use_wnb=False, wnb_project="", wnb_entity="", device="cpu", seed=1, normalize_obs=False, max_episode_steps=150, work_dir="runs", save_model=False, exp_name="v1")

    :param tbptt: Chunk size for Truncated Backpropagation Through Time (TBPTT).
    :type tbptt: int


.. py:class:: cleanmarl.maddpg_continuous.Args(env_type="pz", env_name="multiwalker_v9", env_family="sisl", agent_ids=True, normalize_obs=False, normalize_reward=False, max_episode_steps=150, actor_hidden_dim=64, actor_num_layers=1, critic_hidden_dim=256, critic_num_layers=1, total_timesteps=500000, buffer_size=10000, batch_size=10, minibatch_size=6, train_freq=1, optimizer="Adam", learning_rate_actor=0.00025, learning_rate_critic=0.00025, gamma=0.99, target_network_update_freq=1, polyak=0.005, clip_gradients=-1, device="cpu", seed=1, work_dir="runs", save_model=False, exp_name="v1", log_every=10, eval_steps=50, num_eval_ep=10, use_wnb=False, wnb_project="", wnb_entity="")

    :param env_type: Type of environment: ``pz`` for PettingZoo or ``mamujoco`` for MaMuJoCo.
    :type env_type: str

    :param env_name: Name of the continuous-action environment (``multiwalker_v9``, ``Ant-p2x4``, etc.).
    :type env_name: str
