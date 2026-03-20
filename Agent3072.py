
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import random
from collections import namedtuple, deque
import numpy as np
import pickle

device = 'cuda'
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state'))

class Buffer1(object):
    def __init__(self):
        self.sL = []
        self.aL = []
        self.rL = []

    def push(self, s, a, r):
        self.sL.append(s)
        self.aL.append(a)
        self.rL.append(r)

    def pop(self):
        self.sL.pop(0)
        self.aL.pop(0)
        self.rL.pop(0)
    
    def __len__(self):
        return len(self.sL)

class Model3072a(nn.Module):
    def __init__(self, n_observations, n_actions, n_hiddenPs):
        super(Model3072a, self).__init__()
        self.layer1 = nn.Linear(n_observations, n_hiddenPs)
        self.layer2 = nn.Linear(n_hiddenPs, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        return self.layer2(x)

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class Agent3072: # PS:DQN(Nm1->Nm1); PD:Q(1->2); n-step;
    def __init__(self, agentParasD, nAgent, aID, name='', isDebug=False):
        self.name = name
        self.aID = aID
        self.nAgent = nAgent
        self.isDebug = isDebug

        self.nStep = agentParasD['nStep'][0]

        self.lrPS = agentParasD['lrL'][0][0]
        self.lrPD = agentParasD['lrL'][0][1]

        self.epsilonPS = agentParasD['epsilonL'][0][0]
        self.epsilonPD = agentParasD['epsilonL'][0][1]

        self.gamma = 1
        self.dL = [self.gamma**i for i in range(self.nStep)]

        self.buffer1 = Buffer1()

        self.memorySizePS = agentParasD['memorySizeL'][0][0]
        self.memoryPS = ReplayMemory(self.memorySizePS)

        self.batchSizePS = agentParasD['batchSizeL'][0][0]

        self.n_hiddenPsPS = agentParasD['n_hiddenPsL'][0][0]
        self.modelPS = Model3072a(nAgent-1, nAgent-1, self.n_hiddenPsPS).to(device)
        self.targetPS = Model3072a(nAgent-1, nAgent-1, self.n_hiddenPsPS).to(device)
        self.targetPS.load_state_dict(self.modelPS.state_dict())
        self.targetPS.eval()

        self.QPD = torch.zeros(2, 2, device=device)

        self.optimizerPS = optim.Adam(self.modelPS.parameters(), lr=self.lrPS)
        
        self.targetUpdateIntervalPS = agentParasD['targetUpdateIntervalL'][0][0]
        
        self.countUpdatePS = 0

        actionsPDA = np.random.choice(2, nAgent-1)
        self.actionsPDT = torch.tensor(actionsPDA, device=device, dtype=torch.float32).unsqueeze(0)

    def save(self, dirName, ep):
        torch.save(self.modelPS.state_dict(), f'{dirName}/Ep{ep}_Agent{self.aID:02d}_modelPSw.pth')
        torch.save(self.targetPS.state_dict(), f'{dirName}/Ep{ep}_Agent{self.aID:02d}_targetPSw.pth')

        torch.save(self.QPD, f'{dirName}/Ep{ep}_Agent{self.aID:02d}_QPD.pt')
        
        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_memoryPS.pickle'
        f01 = open(filePath1, 'wb')
        pickle.dump(self.memoryPS, f01)
        f01.close()

        torch.save(self.actionsPDT, f'{dirName}/Ep{ep}_Agent{self.aID:02d}_actionsPDT.pt')

        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_buffer1.pickle'
        f01 = open(filePath1, 'wb')
        pickle.dump(self.buffer1, f01)
        f01.close()

        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_otherObjs.pickle'
        f01 = open(filePath1, 'wb')
        pickle.dump(self.countUpdatePS, f01)
        f01.close()

    def load(self, dirName, ep):
        self.modelPS.load_state_dict(torch.load(f'{dirName}/Ep{ep}_Agent{self.aID:02d}_modelPSw.pth', weights_only=True))
        self.targetPS.load_state_dict(torch.load(f'{dirName}/Ep{ep}_Agent{self.aID:02d}_targetPSw.pth', weights_only=True))

        self.QPD = torch.load(f'{dirName}/Ep{ep}_Agent{self.aID:02d}_QPD.pt', weights_only=True)
        
        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_memoryPS.pickle'
        f01 = open(filePath1, 'rb')
        self.memoryPS = pickle.load(f01)
        f01.close()

        self.actionsPDT = torch.load(f'{dirName}/Ep{ep}_Agent{self.aID:02d}_actionsPDT.pt', weights_only=True)
        
        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_buffer1.pickle'
        f01 = open(filePath1, 'rb')
        self.buffer1 = pickle.load(f01)
        f01.close()
        
        filePath1 = f'{dirName}/Ep{ep}_Agent{self.aID:02d}_otherObjs.pickle'
        f01 = open(filePath1, 'rb')
        self.countUpdatePS = pickle.load(f01)
        f01.close()
    
    def storeMemory(self, state, action, reward, next_state):
        assert state[0] in ['PS']
        
        if state[0] == 'PS':
            self.memoryPS.push(state[1], action, reward, next_state)
        else:
            print(f'problem: storeMemory: agent {self.aID}')

    def selectAction(self, state):
        assert state[0] in ['PS', 'PD']
        
        if state[0] == 'PS':
            return self.selectActionPS(state[1])
        else: # state[0] == 'PD'
            return self.selectActionPD(state[1])
        
    def selectActionPS(self, s1): # s1 = tensor([[LaPD_1, ...]]) --> tensor([[aPS]])
        a = None
        if self.epsilonPS > np.random.random():
            if self.isDebug:
                print('PS random')
            a = torch.randint(self.nAgent-1, (1,1), device=device, dtype=torch.long)
        else:
            with torch.no_grad():
                Qs = self.modelPS(s1)
                a = Qs.max(1).indices.view(1, 1)
        return a

    def selectActionPD(self, s1): # tensor([[LaPD_j]]) --> tensor([[aPD]])
        if self.epsilonPD > np.random.random():
            if self.isDebug:
                print('PD random')
            return torch.randint(2, (1,1), device=device, dtype=torch.long)
        else:
            Qs = self.QPD[s1[0]]
            if Qs[0,0] == Qs[0,1]:
                a = torch.randint(2, (1,1), device=device, dtype=torch.long)
            else:
                a = Qs.max(1).indices.view(1, 1)
            return a

    def updateTargetPS(self):
        self.targetPS.load_state_dict(self.modelPS.state_dict())

    def updatePS(self):
        if len(self.memoryPS) < self.batchSizePS:
            return
        if self.isDebug:
            print('updatePS')
        transitions = self.memoryPS.sample(self.batchSizePS)
        batch = Transition(*zip(*transitions))

        s1PS = torch.cat(batch.state) # [[LaPD_1, ...], ...]
        aPS = torch.cat(batch.action) # [[aPS], ...]
        rPS = torch.cat(batch.reward) # [Racc, ...]
        next_state_PS_mask = [True if sp[0] == 'PS' else False for sp in batch.next_state]
        next_state_PD_mask = [True if sp[0] == 'PD' else False for sp in batch.next_state]
        
        Qs1aPS = self.modelPS(s1PS).gather(1, aPS)

        maxQsp1PS = torch.zeros(self.batchSizePS, device=device)
        with torch.no_grad():
            if sum(next_state_PS_mask) > 0:
                sp1PS_PS = torch.cat([sp[1] for sp in batch.next_state if sp[0] == 'PS'])
                aT = self.modelPS(sp1PS_PS).max(1).indices.view(-1, 1)
                maxQsp1PS[next_state_PS_mask] = self.targetPS(sp1PS_PS).gather(1, aT).view(-1)
            if sum(next_state_PD_mask) > 0:
                sp1PS_PD = torch.cat([sp[1] for sp in batch.next_state if sp[0] == 'PD'])
                maxQsp1PS[next_state_PD_mask] = self.QPD[sp1PS_PD.squeeze(1)].max(1).values
        
        GPS = (maxQsp1PS * self.gamma**self.nStep) + rPS

        criterion = nn.SmoothL1Loss()
        loss = criterion(Qs1aPS, GPS.unsqueeze(1))

        self.optimizerPS.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.modelPS.parameters(), 100)
        self.optimizerPS.step()

        self.countUpdatePS += 1
        if self.countUpdatePS % self.targetUpdateIntervalPS == 0:
            self.updateTargetPS()

    def updatePD1(self, s, a, r, sp): # ['PD', [[LaPD_1]]], [[aPD]], [rPD], xxx
        if self.isDebug:
            print('updatePD1')
        
        if sp[0] == 'PS':
            with torch.no_grad():
                a1 = self.modelPS(sp[1]).max(1).indices.view(-1, 1)
                maxQsp1PD = self.targetPS(sp[1]).gather(1, a1).view(-1)[0]
        elif sp[0] == 'PD':
            maxQsp1PD = self.QPD[sp[1][0]].max(1).values[0].detach()
        else: # END
            maxQsp1PD = 0

        G = (maxQsp1PD * self.gamma**self.nStep) + r[0]

        self.QPD[s[1][0,0], a[0,0]] += self.lrPD * (G - self.QPD[s[1][0,0], a[0,0]])

    def updateMain1(self, s, a, Racc, sp):
        assert s[0] in ['PS', 'PD']
        if s[0] == 'PS':
            self.storeMemory(s, a, Racc, sp)
            self.updatePS()
        else: # s[0] == 'PD'
            self.updatePD1(s, a, Racc, sp)

    def storeBuffer1(self, s, a, r, sp):
        assert s[0] in ['PS', 'PD']
        self.buffer1.push(s, a, r)
        if len(self.buffer1) >= self.nStep:
            Racc = sum( map(lambda a,b: a*b, self.buffer1.rL, self.dL) )
            self.updateMain1(self.buffer1.sL[0], self.buffer1.aL[0], Racc, sp)
            self.buffer1.pop()
        if sp[0] == 'END':
            while len(self.buffer1) > 0:
                Racc = sum( map(lambda a, b: a*b, self.buffer1.rL, self.dL) )
                self.updateMain1(self.buffer1.sL[0], self.buffer1.aL[0], Racc, sp)
                self.buffer1.pop()


if __name__ == '__main__':
    agentParasD = {'nStep': (1, 'nStep'),
                   'lrL': ([0.005, 0.005], 'lr'),
                   'epsilonL': ([0.01, 0.01], 'eps'),
                   'memorySizeL': ([160], 'memS'),
                   'batchSizeL': ([32], 'batS'),
                   'targetUpdateIntervalL': ([100], 'tarUI'),
                   'n_hiddenPsL': ([256], 'nhidP')
                   }
    nAgent = 10
    i = 1
    agent1 = Agent3072(agentParasD, nAgent, i, isDebug=True)
    print(agent1.QPD)




