\# DeepCard-RL



\## Deep Reinforcement Learning for Strategic Decision Making in a Custom Card Game



!\[Python](https://img.shields.io/badge/Python-3.11-blue)

!\[PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)

!\[Reinforcement Learning](https://img.shields.io/badge/Reinforcement-Learning-green)



\---



\# Overview



\*\*DeepCard-RL\*\* is a Deep Reinforcement Learning project that trains an autonomous agent to make strategic decisions in a custom card comparison game.



The main goal of the project is to design an agent that learns an optimal feature-selection strategy through interaction with an environment instead of relying on manually defined rules.



The project implements a complete Reinforcement Learning pipeline:



\* Custom game environment

\* POMDP formulation

\* Observation engineering

\* Reward shaping

\* Deep Q-Network (DQN)

\* Experience replay

\* Target network stabilization

\* Self-play training

\* Evaluation against baseline agents



\---



\# Game Description



The environment represents a two-player card comparison game.



Each player owns a deck of cards. During every round:



1\. A card is revealed from each player.

2\. The acting player selects one feature from the available card attributes.

3\. The selected feature values are compared.

4\. The winner receives both cards.

5\. The game continues until a terminal condition is reached.



The agent's objective is:



> Learn which card feature should be selected in different game situations to maximize the probability of winning.



\---



\# Reinforcement Learning Formulation



The problem is modeled as a \*\*Partially Observable Markov Decision Process (POMDP)\*\*.



The agent does not have access to the complete hidden game state. Instead, it receives an observation vector containing relevant information about the current situation.



\---



\# Observation Space



The observation builder converts the game state into a numerical feature vector.



\## Card Features



For each card attribute:



\* Feature value is normalized.

\* Feature direction is included.



Each feature contributes two values:



```

Normalized Value

Feature Direction

```



\---



\## Environment Features



Additional state information:



```

1\. Current player's remaining cards

2\. Opponent's remaining cards

3\. Normalized round progress

```



The observation size is dynamically calculated:



```

Observation Size =

(Number of Card Features × 2) + 3

```



This design allows the agent to combine card-level information with global game context.



\---



\# Action Space



Each action corresponds to selecting one available card feature.



The agent learns a policy:



```

Game Situation → Best Feature Selection

```



instead of using manually designed strategies.



\---



\# Reward Engineering



A carefully designed reward function was implemented to provide meaningful learning signals.



The total reward combines:



\* Immediate round outcome

\* Current game advantage

\* Final game result

\* Dynamic loss penalty



\---



\## Round Reward



Winning a round:



```

+1

```



Losing a round:



```

\-1

```



\---



\## State Reward



The agent receives additional feedback based on the difference between players' card counts.



Formula:



\[

R\_{state} =

\\frac{AgentCards-OpponentCards}{TotalCards}

]



Weight:



```

STATE\_REWARD\_WEIGHT = 0.5

```



This encourages the agent to improve its long-term position.



\---



\## Terminal Reward



The final game result receives a larger contribution:



```

TERMINAL\_REWARD\_WEIGHT = 10

```



This prevents the agent from focusing only on short-term victories.



\---



\## Dynamic Loss Penalty



Additional penalty:



\[

R\_{loss}= -1-\\alpha(1-\\frac{AgentCards}{TotalCards})

]



where:



```

α = 0.5

```



\---



\# DQN Agent Architecture



The project uses a Deep Q-Network agent.



The agent consists of:



```

&#x20;            +----------------+

&#x20;            | Policy Network |

&#x20;            +----------------+

&#x20;                    |

&#x20;                    |

&#x20;            +----------------+

&#x20;            | Target Network |

&#x20;            +----------------+



&#x20;            Replay Buffer

```



\---



\# Neural Network Architecture



The Q-network is a fully connected feed-forward neural network.



Architecture:



```

Input Observation



&#x20;       |

&#x20;       v



Linear(input\_size,128)



&#x20;       |

&#x20;      ReLU



&#x20;       |

&#x20;       v



Linear(128,128)



&#x20;       |

&#x20;      ReLU



&#x20;       |

&#x20;       v



Linear(128,action\_size)



&#x20;       |

&#x20;       v



Q-values for Actions

```



The network predicts the expected value of every possible action.



\---



\# DQN Training Algorithm



The agent uses:



\* Epsilon-greedy exploration

\* Experience replay

\* Target network

\* Adam optimizer

\* Mean Squared Error loss



The target value is calculated using:



\[

Q\_{target}=r+\\gamma max(Q(s',a'))

]



\---



\# Training Configuration



| Parameter               |          Value |

| ----------------------- | -------------: |

| Discount Factor (Gamma) |           0.99 |

| Learning Rate           |          0.001 |

| Batch Size              |             64 |

| Replay Buffer Size      |         100000 |

| Minimum Replay Size     |           1000 |

| Target Network Update   | Every 10 steps |

| Training Episodes       |            500 |

| Hidden Layers           |      \[128,128] |



\---



\# Baseline Agents



The trained DQN agent was evaluated against:



\## Random Agent



Selects actions randomly.



\## Heuristic Agent



Uses manually designed strategies based on card features.



These baselines provide performance comparisons.



\---



\# Experiments



Experiments were performed using two card datasets:



\* Motorcycle Cards

\* Airplane Cards



Evaluation metrics:



\* Win Rate

\* Average Reward

\* Average Episode Length



\---



\# Results



\## Evaluation Results



| Dataset    | Opponent  | Win Rate | Average Reward | Average Length |

| ---------- | --------- | -------: | -------------: | -------------: |

| Motorcycle | Random    |    89.3% |          23.81 |         247.77 |

| Motorcycle | Heuristic |    96.7% |          37.15 |          86.50 |

| Airplane   | Random    |    97.6% |          24.93 |         210.31 |

| Airplane   | Heuristic |    97.7% |          71.21 |         176.91 |



The results demonstrate that the DQN agent successfully learns effective decision-making strategies and achieves strong performance against baseline opponents.



\---



\# Project Structure



```

DeepCard-RL/



├── agents/

│   ├── dqn\_agent.py

│   ├── heuristic\_agent.py

│   └── random\_agent.py



├── core/

│   ├── environment.py

│   ├── card.py

│   ├── deck.py

│   └── player.py



├── models/

│   └── q\_network.py



├── memory/

│   └── replay\_buffer.py



├── training/

│   ├── trainer.py

│   └── self\_play\_trainer.py



├── evaluation/



├── experiments/



├── datasets/



├── results/



├── tests/



├── train.py

├── evaluate.py

├── play.py



└── requirements.txt

```



\---



\# Installation



Clone the repository:



```bash

git clone https://github.com/aysansparrow-coder/DeepCard-RL.git

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\---



\# Running the Project



\## Training



```bash

python train.py

```



\## Evaluation



```bash

python evaluate.py

```



\## Playing



```bash

python play.py

```



\---



\# Future Improvements



Possible extensions:



\* Double DQN

\* Prioritized Experience Replay

\* PPO-based agents

\* More advanced opponent modeling

\* Larger self-play experiments

\* Hyperparameter optimization

\* Interactive visualization dashboard



\---



\# Technologies



\* Python

\* PyTorch

\* NumPy

\* Deep Reinforcement Learning

\* Neural Networks

\* Git/GitHub



\---



\# Author



\*\*Aysan Farajzadeh\*\*



AI Engineering Portfolio



