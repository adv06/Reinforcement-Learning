import numpy as np
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# overrides neural network of pytorch
class PolicyNetwork(nn.Module):

    def __init__(self, lr, input_dims, n_actions):
        super(PolicyNetwork, self).__init__()

        # *input dims --> only one value must be unpacked
        self.fc1 = nn.Linear(*input_dims, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, n_actions)

        # parameters are the weights for the model
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x= F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x


class PolicyGradientAgent():
    def __init__(self, lr, input_dims, gamma = 0.99, n_actions = 4):
        self.gamma = gamma 
        self.lr = lr
        self.reward_memory = []
        self.action_memory = []

        self.policy = PolicyNetwork(self.lr, input_dims, n_actions)

    
    def choose_action(self, observation):
        
        # convert to pytorch tensor
        state = T.Tensor([observation]).to(self.policy.device)

        # input state into NN and get back probability distributions for action
        probabilities = F.softmax(self.policy.forward(state))

        # random choice based on custom distribution
        action_probs = T.distributions.Categorical(probabilities)
        
        action = action_probs.sample()

        # we will backpropagate this to get the gradient
        log_probs = action_probs.log_prob(action)

        self.action_memory.append(log_probs)

        return action.item()

    def store_rewards(self, reward):
        self.reward_memory.append(reward)

    
    def learn(self):

        # pytorch specific
        self.policy.optimizer.zero_grad()

        # G_t = R_t+1 + gamma * R_t+2 +gamma**2 * r_t+3 ...

        G = np.zeros_like(self.reward_memory, dtype = np.float64)
        for t in range(len(self.reward_memory)):
            G_sum = 0
            discount = 1
            for k in range(t, len(self.reward_memory)):
                G_sum += self.reward_memory[k] * discount
                discount *= self.gamma
            G[t] = G_sum 
        G = T.tensor(G, dtype=T.float).to(self.policy.device)

        loss = 0
        #combines G and self.action_memory into tuple
        for g, logrpob in zip(G, self.action_memory):
            # maximize g * logprobs so minimize -g*logprobs (gradient descent only)
            loss += -g*logrpob
        
        #backpropagate.
        loss.backward()

        self.policy.optimizer.step()

        self.reward_memory = []
        self.action_memory = []





