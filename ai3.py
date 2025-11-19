import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import random
import kymnasium as kym 
import pickle
import os

# 하이퍼파라미터, 상수 정의

BUFFER_SIZE = int(1e5)
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-4
UPDATE_EVERY = 4
TARGET_UPDATE_EVERY = 1000
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.9995

STATE_SIZE = 185
ACTION_SIZE = 3

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_FILENAME = 'dqn_avoid_blurp_agent.pkl'
ENV_ID = 'kymnasium/AvoidBlurp-Normal-v0'


# --------- DQN 모델 정의 -------------------------------------------------------------

class QNetwork(nn.Module):
    """Deep Q-Network 모델"""
    def __init__(self, state_size, action_size, seed):
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# ---------- 리플레이 버퍼 -----------------------------------------------------

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

 # 경험을 저장하고 샘플링하는 버퍼
class ReplayBuffer:
    def __init__(self, buffer_size, batch_size, seed):
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = Transition
        self.seed = random.seed(seed)
    
    def add(self, state, action, reward, next_state, done):
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)
    
    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)
        
        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences if e is not None])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float().to(device)
        
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return len(self.memory)


# ----------- 에이전트 --------------------------

class DQNAgent:
    def __init__(self, state_size, action_size, seed):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        
        self.qnetwork_local = QNetwork(state_size, action_size, seed).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed).to(device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=LR)
        
        self.memory = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE, seed)
        self.t_step = 0

    def step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
        
        self.t_step = (self.t_step + 1) % UPDATE_EVERY
        if self.t_step == 0 and len(self.memory) > BATCH_SIZE:
            experiences = self.memory.sample()
            self.learn(experiences, GAMMA)
        
        if self.t_step % TARGET_UPDATE_EVERY == 0:
            self.target_update()

    def act(self, state, eps=0.0):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval() 
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train() 
        
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones = experiences

        Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))

        Q_expected = self.qnetwork_local(states).gather(1, actions)

        loss = nn.MSELoss()(Q_expected, Q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def target_update(self):
        for target_param, local_param in zip(self.qnetwork_target.parameters(), self.qnetwork_local.parameters()):
            target_param.data.copy_(local_param.data)

    def save(self, filename: str): # 피클
        original_device = next(self.qnetwork_local.parameters()).device
        self.qnetwork_local.to('cpu')
        self.qnetwork_target.to('cpu')
        
        with open(filename, 'wb') as f:
            pickle.dump(self, f)
            
        self.qnetwork_local.to(original_device)
        self.qnetwork_target.to(original_device)
        print(f"\n\n학습된 에이전트 객체가 저장됨.", flush=True)


    @classmethod
    def load(cls, filename: str):
        #피글 파일에서 로드
        if not os.path.exists(filename):
            raise FileNotFoundError(f"'{filename}' 파일을 찾을 수 없습니다.")

        print(f"에이전트 객체를 로드 중...", flush=True)
        with open(filename, 'rb') as f:
            agent = pickle.load(f)
        
        agent.qnetwork_local.to(device)
        agent.qnetwork_target.to(device)
        print("에이전트 로드 성공.", flush=True)
        return agent


# --------- 커스텀 보상 함수 및 상태 전처리 --------------------------

# 관찰 딕셔너리를 1차원 벡터로 전처리
def preprocess_state(obs: dict) -> np.ndarray:
    player_data = obs['player'] 
    enemies_data = obs['enemies'].flatten() 
    state_vector = np.concatenate([player_data, enemies_data])
    return state_vector

# 보상 함수
def custom_reward(obs: dict, done: bool) -> float:
    if done:
        return -100.0
    
    custom_r = 0.1
    
    player_pos_x = obs['player'][0]
    enemies_matrix = obs['enemies']
    
    active_enemies = enemies_matrix[enemies_matrix[:, 1] > 0] 
    
    if len(active_enemies) > 0:
        x_distances = np.abs(active_enemies[:, 0] - player_pos_x)
        min_x_dist = np.min(x_distances)
        
        if min_x_dist < 50:
            custom_r -= 0.1
        elif min_x_dist > 100:
             custom_r += 0.05

    return custom_r


# ------------ 학습, 테스트 루프 ------------------------------------

def run_game(agent, env_id: str, is_train: bool, is_test_run: bool = False, eps: float = 0.0):
   
    env = gym.make(
        id=env_id, 
        render_mode='rgb_array' if is_train else 'human', 
        bgm=False, 
        obs_type='custom'
    )
    
    obs, info = env.reset()
    state = preprocess_state(obs)
    score = 0
    
    done = False
    truncated = False
    
    while not done and not truncated:
        action = agent.act(state, eps)
        
        obs_next, reward_orig, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        reward = custom_reward(obs_next, done)
        
        next_state = preprocess_state(obs_next)
        
        if is_train:
            agent.step(state, np.array([action]), reward, next_state, done)
        
        state = next_state
        score += reward
        
    # 최종 테스트가 아닐 때만 환경 닫기
    if not is_test_run:
        env.close()
    
    # 테스트 시 창 유지를 위해 환경 객체와 점수를 함께 반환합니다.
    return score, env

# 학습 함수
def train_dqn(env_id: str, n_episodes: int = 2000):
    
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE, seed=0)
    scores_deque = deque(maxlen=100)
    eps = EPS_START
    
    print(f"DQN 학습 시작 (장치: {device})", flush=True)
    print("-" * 30, flush=True)

    for i_episode in range(1, n_episodes + 1):
        # 학습 시에는 is_test_run=False
        score, _ = run_game(agent, env_id, is_train=True, is_test_run=False, eps=eps) 
        
        scores_deque.append(score)
        eps = max(EPS_END, eps * EPS_DECAY)
        
        print(f'\r에피소드 {i_episode:4d}\t평균 점수: {np.mean(scores_deque):8.2f}\tEpsilon: {eps:.4f}', end="", flush=True)
        if i_episode % 100 == 0:
            print(f'\r에피소드 {i_episode:4d}\t평균 점수: {np.mean(scores_deque):8.2f}\tEpsilon: {eps:.4f}', flush=True)

    agent.save(MODEL_FILENAME)

def test_dqn(env_id: str):
    # 테스트, 파일 없으면 나가기
    if not os.path.exists(MODEL_FILENAME):
        print("파일 없음")
        return

    agent = DQNAgent.load(MODEL_FILENAME)
    
    print("-" * 30, flush=True)
    print("로드된 에이전트로 테스트 플레이 시작", flush=True)
    
    # is_test_run=True로 설정하여 창을 유지하고 env 객체를 받습니다.
    score, env = run_game(agent, env_id, is_train=False, is_test_run=True, eps=0.0) 
    print(f"테스트 플레이 최종 점수: {score:.2f}", flush=True)
    
    # 테스트 끝나고 유지
    print("\n----------------------------------------------------", flush=True)
    print("테스트 완료.", flush=True)
    print("창을 닫으려면 Enter.", flush=True)
    input()
    
    # 사용자가 Enter 키를 누르면 환경을 정리하고 창을 닫습니다.
    env.close() 

# ------------- 메인 실행 ------------------------------
if __name__ == '__main__':
    
    if os.path.exists(MODEL_FILENAME):
        print("-" * 50, flush=True)
        print("학습된 에이전트 파일 존재.", flush=True)
        print("학습된 에이전트를 로드하여 테스트 플레이 시작.", flush=True)
        print("-" * 50, flush=True)
        
        test_dqn(ENV_ID)
        
    else:
        print("-" * 50, flush=True)
        print("학습된 에이전트 파일이 없음. 새로 학습을 시작.", flush=True)
        print("-" * 50, flush=True)
        
        # 학습 시작
        train_dqn(ENV_ID, n_episodes=2000)
        
        # 학습 끝나면 테스트 시작
        test_dqn(ENV_ID)


# # 내가 플레이하기 !!
# kymnasium_env_id = "kymnasium/AvoidBlurp-Normal-v0"

# kym.avoid_blurp.ManualPlayWrapper(
#     env_id=kymnasium_env_id,
#     debug=False,   
#     render_mode="human",
#     bgm=True,
#     obs_type="custom"
# ).play()