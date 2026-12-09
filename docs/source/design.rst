Training details
================

Replay buffers
--------------

In single-agent RL, the replay buffer commonly stores environment transitions in the form ``(obs, action, reward, done, next_obs)``.
However, many MARL algorithms use replay buffers that store **entire episodes** instead.
We use episode-based replay buffers for all implemented off-policy algorithms (VDN, QMIX, MADDPG and FACMAC).

Episode-based replay buffers are easier to handle when training **recurrent policies**, since we have access to full sequences and can use accurate hidden states.
VDN's recurrent implementation now uses complete episodes and ``tbptt`` rather than transition sequences with ``seq_length`` and ``burn_in``.


Parallel environments
---------------------

Parallel environments are particularly useful for **on-policy** algorithms, since we need to collect new trajectories at each training step using the current policy.  
For **off-policy** algorithms, however, the training data is sampled from a replay buffer, so how fast we fill the buffer matters less because off-policy methods can be trained using data from older policies.

Parallel environments may even perform worse compared to single-environment versions.
If we update the policies every ``train_freq`` episodes in a single-environment setting, we would update them every ``num_envs * train_freq`` episodes in vectorized VDN and QMIX.
To compensate for this, instead of backpropagating once per training step, we perform **multiple epochs of training** per step in the parallel setting, using ``n_epochs`` for VDN and QMIX and ``epochs`` for MADDPG and FACMAC.

When using multiple environments in parallel with recurrent policies, some episodes may complete before others. We track *alive environments* at each timestep using ``get_env_mask()``. The recurrent states retain their full environment and agent dimensions when episodes finish.

TD returns & advantages
-----------------------

For TD(λ) returns, we use the recursive formula from `Reconciling λ-Returns with Experience Replay (Equation 3) <https://arxiv.org/pdf/1810.09967>`_ . We start with :math:`R^{\lambda}_T = 0`

.. math::

   \begin{align}
   R^{\lambda}_t &= R^{(1)}_t + \gamma \lambda \Big[ R^{\lambda}_{t+1} - V_{t+1} \Big] \\
   &= r_t + \gamma  \Big[ \lambda R^{\lambda}_{t+1} + (1-\lambda) V_{t+1} \Big]
   \end{align}

For PPO, :math:`V_{t+1}` is the next collected value estimate. For COMA, it is the target critic's value of the next collected action, rather than a maximum over actions. The next value is zero at the end of the episode.

The current scripts end collection on either termination or truncation. Off-policy replay stores ``terminated or truncated`` as ``done``, so targets do not bootstrap at time limits. On-policy returns also use zero continuation at episode boundaries. The separate ``coma_lbf.py`` variant no longer exists.

For PPO, we don't directly estimate the advantages using GAE; instead, we use the TD(λ) returns by exploiting the following formula, which can be found on `page 47 in David Silver's lecture 4 <https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/lecture-4-model-free-prediction-.pdf>`_

.. math::

  A(s_t,a_t) = R^{\lambda}_t -V(s_t)


Recurrent policies
------------------

Instead of unrolling recurrent policies over the entire episode, we split them into **short chunks** and backpropagate only over those chunks.
The chunk size is configured using the ``tbptt`` argument.
After each chunk, both the LSTM hidden state and cell state are detached. Gradients accumulate across chunks before the optimizer step.
To unroll over the full episode, set ``tbptt`` to the maximum episode length (the environment’s ``max_episode_steps``).


.. code-block:: python

    actor_optimizer.zero_grad()
    h = None
    for start in range(0, b_obs.size(1), args.tbptt):
        end = start + args.tbptt
        # Compute the masked actor loss for this chunk.
        ...
        actor_loss.backward()
        h = (h[0].detach(), h[1].detach())
    actor_optimizer.step()
