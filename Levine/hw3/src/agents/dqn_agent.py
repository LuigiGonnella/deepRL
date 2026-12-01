from typing import Sequence, Callable, Tuple, Optional

import torch
from torch import nn

import numpy as np

from infrastructure import pytorch_util as ptu


class DQNAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        num_actions: int,
        make_critic: Callable[[Tuple[int, ...], int], nn.Module],
        make_optimizer: Callable[[torch.nn.ParameterList], torch.optim.Optimizer],
        make_lr_schedule: Callable[
            [torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler
        ],
        discount: float,
        target_update_period: int,
        use_double_q: bool = False,
        clip_grad_norm: Optional[float] = None,
    ):
        super().__init__()

        self.critic = make_critic(observation_shape, num_actions)
        self.target_critic = make_critic(observation_shape, num_actions)
        self.critic_optimizer = make_optimizer(self.critic.parameters())
        self.lr_scheduler = make_lr_schedule(self.critic_optimizer)

        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.discount = discount
        self.target_update_period = target_update_period
        self.clip_grad_norm = clip_grad_norm
        self.use_double_q = use_double_q

        self.critic_loss = nn.MSELoss()

        self.update_target_critic()

    def get_action(self, observation: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Epsilon-greedy action selection (default epsilon=0 for deterministic/greedy policy).
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]

        # get the action from the critic using an epsilon-greedy strategy
        #our critic gets as input the single state s' and geenrates a value for each action a', so it is easier to get argmax(a') with a single pass instead of #actions passes
        with torch.no_grad():
            q_values = self.critic(observation)
        
        greedy_action = torch.argmax(q_values, dim = -1).item()

        p = torch.rand(()).item() <= (1 - epsilon)

        if p: #greedy
            action = greedy_action
        else: #random excluding greedy (original eps-greedy includes greedy action here)
            candidates = torch.arange(self.num_actions) 
            mask = candidates != greedy_action
            candidates = candidates[mask]
            idx = torch.randint(candidates.numel(), size=()).item()
            action = candidates[idx].item()

        return action

    def update_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> dict:
        """Update the DQN critic, and return stats for logging."""
        (batch_size,) = reward.shape

        # Compute target values
        with torch.no_grad():
            #compute target values
            next_qa_values = self.target_critic(next_obs) #(B,A)
            B = next_qa_values.shape[0]

            if self.use_double_q:
                # double-Q target action selection --> use online critic to choose best action but evaluate value on target critic
                qa_values = self.critic(next_obs)
                next_action = torch.argmax(qa_values, dim = -1, keepdim=True) #(B, 1)
            else: #use target critic to choose next action
                next_action = torch.argmax(next_qa_values, dim = -1, keepdim=True) #(B, 1)
                

            next_action = next_action.squeeze(1) #(B,)

            #evaluate next q_values on target critic
            next_q_values = next_qa_values[torch.arange(B), next_action] #(B,)
            assert next_q_values.shape == (batch_size,), next_q_values.shape

            target_values = reward + (1 - done.float()) * self.discount * next_q_values
            assert target_values.shape == (batch_size,), target_values.shape
        


        # train the critic with the target values
        qa_values = self.critic(obs)
        q_values = qa_values[torch.arange(B), action] #(B,)
        loss = torch.mean(torch.square(q_values - target_values))

        self.critic_optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad.clip_grad_norm_(
            self.critic.parameters(), self.clip_grad_norm or float("inf")
        )
        self.critic_optimizer.step()

        self.lr_scheduler.step()

        return {
            "critic_loss": loss.item(),
            "q_values": q_values.mean().item(),
            "target_values": target_values.mean().item(),
            "grad_norm": grad_norm.item(),
        }

    def update_target_critic(self):
        self.target_critic.load_state_dict(self.critic.state_dict())

    def update(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
        step: int,
    ) -> dict:
        """
        Update the DQN agent, including both the critic and target.
        """
        # update the critic, and the target if needed
        critic_stats = self.update_critic(obs, action, reward, next_obs, done)
        if step % self.target_update_period == 0: 
            self.update_target_critic()

        return critic_stats
