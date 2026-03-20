
import time
import datetime
import os
from collections import namedtuple
import numpy as np
import random
import openpyxl
from python_calamine import CalamineWorkbook
import pickle
import sys

import torch

from Agent3072 import *

SimParameters = namedtuple('SimParameters', ('interactionName', 'infoCat', 'infoCatP', 'gameName', 'gamePayoff', 'algoName', 'agentParasD', 'nAgent', 'nRound'))

def mainTrain(simP, dirName1, simStart, simEnd, epStart, epEnd, epSaveL):
    np.random.seed()
    random.seed()
    
    opLL = []
    for i in range(simP.nAgent):
        opL = list(range(simP.nAgent))
        opL.remove(i)
        opLL.append(opL)
    i2aDL = []
    for i in range(simP.nAgent):
        i2aD = {k: v for v, k in enumerate(opLL[i])}
        i2aDL.append(i2aD)
    mask0 = torch.logical_not(torch.eye(simP.nAgent, dtype=torch.bool, device=device))
    
    for sim in range(simStart, simEnd + 1):
        dirName = f'{dirName1}/sim{sim:03d}'
        if not os.path.exists(dirName):
            os.makedirs(dirName)
        print(dirName)
        sys.stdout.flush()

        saveEvery = 100
        nElement1 = 4
        nElement2 = 2

        
        AgentPSTe = np.zeros((epEnd // saveEvery, simP.nAgent*simP.nAgent), dtype=int)
        
        StatQPDavgTe = np.zeros((epEnd // saveEvery, nElement1))
        StatQPDvarTe = np.zeros((epEnd // saveEvery, nElement1))
        
        AgentRewardT = np.zeros((epEnd, simP.nAgent), dtype=int)
        AgentRewardSumT = np.zeros((epEnd, 1), dtype=int)        
        
        CountOutcomePDT = np.zeros((epEnd, nElement1), dtype=int) # 0:(C,C); 1:(C,D); 2:(D,C); 3:(D,D)

        AgentCountSelectedT = np.zeros((epEnd, simP.nAgent), dtype=int)
        CountSelectedByAPDT = np.zeros((epEnd, nElement2), dtype=int) # Ch, Dh

        AgentPolicyPDTypeTe = np.zeros((epEnd // saveEvery, simP.nAgent), dtype=int)
        CountPolicyPDTypeTe = np.zeros((epEnd // saveEvery, nElement1), dtype=int)
        
        if epStart != 0: # load statistics at the START of simulation
            filePath1 = f'{dirName}/_sim{sim:03d}.xlsx'
            filePath2 = f'{dirName}/_sim{sim:03d}_Ep{epStart}.xlsx'
            if os.path.exists(filePath1):
                if os.path.exists(filePath2):
                    print(f'_Ep{epStart} exist')
                    filePath3 = f'{dirName}/_sim{sim:03d}_EpX.xlsx'
                    os.rename(filePath1, filePath3)
                else:
                    os.rename(filePath1, filePath2)

            wb = CalamineWorkbook.from_path(filePath2)
            
            A1 = wb.get_sheet_by_name(f'AgentPST_every{saveEvery}').to_python()
            AgentPSTe[:epStart // saveEvery] = np.array(A1)[:epStart // saveEvery]

            A1 = wb.get_sheet_by_name(f'StatQPDavgT_every{saveEvery}').to_python()
            StatQPDavgTe[:epStart // saveEvery] = np.array(A1)[:epStart // saveEvery]
            A1 = wb.get_sheet_by_name(f'StatQPDvarT_every{saveEvery}').to_python()
            StatQPDvarTe[:epStart // saveEvery] = np.array(A1)[:epStart // saveEvery]
            
            A1 = wb.get_sheet_by_name('AgentRewardT').to_python()
            AgentRewardT[:epStart] = np.array(A1)[:epStart]
            A1 = wb.get_sheet_by_name('AgentRewardSumT').to_python()
            AgentRewardSumT[:epStart] = np.array(A1)[:epStart]
            A1 = wb.get_sheet_by_name('AgentCountSelectedT').to_python()
            AgentCountSelectedT[:epStart] = np.array(A1)[:epStart]
            A1 = wb.get_sheet_by_name('CountSelectedByAPDT').to_python()
            CountSelectedByAPDT[:epStart] = np.array(A1)[:epStart]
            A1 = wb.get_sheet_by_name('CountOutcomePDT').to_python()
            CountOutcomePDT[:epStart] = np.array(A1)[:epStart]

            A1 = wb.get_sheet_by_name(f'AgentPolicyPDTypeT_every{saveEvery}').to_python()
            AgentPolicyPDTypeTe[:epStart // saveEvery] = np.array(A1)[:epStart // saveEvery]
            A1 = wb.get_sheet_by_name(f'CountPolicyPDTypeT_every{saveEvery}').to_python()
            CountPolicyPDTypeTe[:epStart // saveEvery] = np.array(A1)[:epStart // saveEvery]

            print(f'sim {sim} Xlsx loaded')
        else:
            pass

        agents = []
        for i in range(simP.nAgent):
            agent = Agent3072(simP.agentParasD, simP.nAgent, i, name = f'{simP.algoName}_{i}')
            agents.append(agent)
        
        if epStart != 0: # load parameters at the START of simulation
            for i in range(simP.nAgent):
                agents[i].load(dirName, epStart)

            filePath1 = f'{dirName}/Ep{epStart}_GlobalObjs.pickle'
            f01 = open(filePath1, 'rb')
            GactionsPDT = pickle.load(f01)
            f01.close()
            print(f'sim {sim} parameters loaded')
        else:
            GactionsPDA = np.random.choice(2, simP.nAgent)
            GactionsPDT = torch.tensor(GactionsPDA, device=device, dtype=torch.float32).unsqueeze(0)
        
        aidA = np.arange(simP.nAgent)
        for ep in range(epStart + 1, epEnd + 1):
            # print(f'Ep {ep}')
            if ep % saveEvery == 0:
                AgentPS = np.zeros(simP.nAgent*simP.nAgent, dtype=int)
            AgentReward = np.zeros(simP.nAgent, dtype=int)
            AgentCountSelected = np.zeros(simP.nAgent, dtype=int)
            CountSelectedByAPD = np.zeros(nElement2, dtype=int)
            CountOutcomePD = np.zeros(nElement1, dtype=int)

            AgentPolicyPDType = np.zeros(simP.nAgent, dtype=int)
            CountPolicyPDType = np.zeros(nElement1, dtype=int)

            agentsMemoryTempD = {}
            
            for r1 in range(simP.nRound):
                # print(f'round {r1}')
                np.random.shuffle(aidA)
                # print(aidA)
                for i in aidA:
                    # PS (i choose j)
                    s1PSi = None
                    if (simP.infoCat in ['local', 'local+o']):
                        s1PSi = agents[i].actionsPDT.clone().detach()
                    elif simP.infoCat == 'global':
                        s1PSi = GactionsPDT[:, mask0[i]].clone().detach()
                    else:
                        print('problem in infoCat')
                    
                    sPSi = ['PS', s1PSi]                    # [[LaPD_1, ...]]
                    aPSi = agents[i].selectAction(sPSi)     # [[aPS]]
                    j = opLL[i][int(aPSi)]
                    b = torch.tensor([[i2aDL[j][i]]], device=device) # [[aPS]]
                    rPSi = torch.tensor([0], device=device) # [0]

                    # i PS save
                    if i in agentsMemoryTempD.keys():
                        agents[i].storeBuffer1(agentsMemoryTempD[i][0], agentsMemoryTempD[i][1], agentsMemoryTempD[i][2], sPSi)
                    agentsMemoryTempD[i] = [sPSi, aPSi, rPSi]

                    # j PS save (mutual update)
                    if simP.algoName[-1] == '2':
                        if (simP.infoCat in ['local', 'local+o']):
                            s1PSj = agents[j].actionsPDT.clone().detach()
                        elif simP.infoCat == 'global':
                            s1PSj = GactionsPDT[:, mask0[j]].clone().detach()
                        else:
                            print('problem in infoCat')
                        sPSj = ['PS', s1PSj]
                        aPSj = b
                        rPSj = torch.tensor([0], device=device)
                        if j in agentsMemoryTempD.keys():
                            agents[j].storeBuffer1(agentsMemoryTempD[j][0], agentsMemoryTempD[j][1], agentsMemoryTempD[j][2], sPSj)
                        agentsMemoryTempD[j] = [sPSj, aPSj, rPSj]
                    
                    # PD (i versus j)
                    s1PDi = None
                    s1PDj = None
                    if (simP.infoCat in ['local', 'local+o']):
                        s1PDi = agents[i].actionsPDT[0, aPSi].clone().detach().long()
                        s1PDj = agents[j].actionsPDT[0, b].clone().detach().long()
                    elif simP.infoCat == 'global':
                        s1PDi = GactionsPDT[0, j].view(1,1).clone().detach().long()
                        s1PDj = GactionsPDT[0, i].view(1,1).clone().detach().long()
                    else:
                        print('problem in infoCat')
                    
                    sPDi = ['PD', s1PDi]                       # [[LaPD_j]]
                    sPDj = ['PD', s1PDj]
                    aPDi = agents[i].selectAction(sPDi)        # [[aPD]]
                    aPDj = agents[j].selectAction(sPDj)
                    rPDi = simP.gamePayoff[aPDi, aPDj].view(1) # [rPD]
                    rPDj = simP.gamePayoff[aPDj, aPDi].view(1)
 
                    # i, j PD save
                    if i in agentsMemoryTempD.keys():
                        agents[i].storeBuffer1(agentsMemoryTempD[i][0], agentsMemoryTempD[i][1], agentsMemoryTempD[i][2], sPDi)
                    if j in agentsMemoryTempD.keys():
                        agents[j].storeBuffer1(agentsMemoryTempD[j][0], agentsMemoryTempD[j][1], agentsMemoryTempD[j][2], sPDj)
                    agentsMemoryTempD[i] = [sPDi, aPDi, rPDi]
                    agentsMemoryTempD[j] = [sPDj, aPDj, rPDj]

                    # record (every round)
                    AgentCountSelected[j] += 1
                    CountSelectedByAPD[int(s1PDi)] += 1
                    if ep % saveEvery == 0:
                        AgentPS[i*simP.nAgent + j] += 1
                    CountOutcomePD[2*int(aPDi) + int(aPDj)] += 1
                    AgentReward[i] += int(rPDi)
                    AgentReward[j] += int(rPDj)

                    # update last action
                    agents[i].actionsPDT[0, int(aPSi)] = aPDj
                    agents[j].actionsPDT[0, int(b)] = aPDi
                    GactionsPDT[0, i] = aPDi
                    GactionsPDT[0, j] = aPDj
                    
                    if simP.infoCat == 'local+o':
                        aA1 = np.arange(simP.nAgent)
                        aA1 = aA1[(aA1 != i) & (aA1 != j)]
                        kA = np.random.choice(aA1, simP.infoCatP, replace=False)
                        for k in kA:
                            agents[k].actionsPDT[0, i2aDL[k][i]] = aPDi
                            agents[k].actionsPDT[0, i2aDL[k][j]] = aPDj
            
            for i in range(simP.nAgent): # END
                agents[i].storeBuffer1(agentsMemoryTempD[i][0], agentsMemoryTempD[i][1], agentsMemoryTempD[i][2], ['END', ''])
            
            # recording (eposide end)
            AgentRewardT[ep-1] = AgentReward
            AgentRewardSumT[ep-1, 0] = np.sum(AgentReward)
            AgentCountSelectedT[ep-1] = AgentCountSelected
            CountSelectedByAPDT[ep-1] = CountSelectedByAPD
            CountOutcomePDT[ep-1] = CountOutcomePD
            
            if ep % saveEvery == 0:
                StatQPDsum = np.zeros(nElement1)
                StatQPDsqSum = np.zeros(nElement1)
                for i in range(simP.nAgent):
                    Q_oC = agents[i].QPD[0]
                    Q_oD = agents[i].QPD[1]
                    StatQPDsum[:2] += Q_oC.view(-1).cpu().numpy()
                    StatQPDsum[2:] += Q_oD.view(-1).cpu().numpy()
                    StatQPDsqSum[:2] += (Q_oC.view(-1).cpu().numpy()) ** 2
                    StatQPDsqSum[2:] += (Q_oD.view(-1).cpu().numpy()) ** 2
                    if Q_oC[0] > Q_oC[1] and Q_oD[0] > Q_oD[1]:
                        CountPolicyPDType[0] += 1
                        AgentPolicyPDType[i] = 0
                    elif Q_oC[0] > Q_oC[1] and Q_oD[0] <= Q_oD[1]:
                        CountPolicyPDType[1] += 1
                        AgentPolicyPDType[i] = 1
                    elif Q_oC[0] <= Q_oC[1] and Q_oD[0] > Q_oD[1]:
                        CountPolicyPDType[2] += 1
                        AgentPolicyPDType[i] = 2
                    else:
                        CountPolicyPDType[3] += 1
                        AgentPolicyPDType[i] = 3
                AgentPolicyPDTypeTe[ep // saveEvery - 1] = AgentPolicyPDType
                CountPolicyPDTypeTe[ep // saveEvery - 1] = CountPolicyPDType

                AgentPSTe[ep // saveEvery - 1] = AgentPS
                StatQPDavgTe[ep // saveEvery - 1] = StatQPDsum / simP.nAgent
                StatQPDvarTe[ep // saveEvery - 1] = (StatQPDsqSum / simP.nAgent) - (StatQPDsum / simP.nAgent) ** 2
            
            if ep % 1000 == 0 or ep == epEnd:
                print(f'sim {sim} ep {ep} completed: CountOutcomePD {CountOutcomePD}; CountSelectedByAPD {CountSelectedByAPD}; CountPolicyPDType {CountPolicyPDType}')
                sys.stdout.flush()

            if (ep in epSaveL) or (ep == epEnd): # save statistics and parameters
                wb = openpyxl.Workbook(write_only=True)
                
                ws = wb.create_sheet('AgentRewardT')
                for e in AgentRewardT:
                    ws.append(list(e))
                ws = wb.create_sheet('AgentRewardSumT')
                for e in AgentRewardSumT:
                    ws.append(list(e))
                ws = wb.create_sheet('AgentCountSelectedT')
                for e in AgentCountSelectedT:
                    ws.append(list(e))
                ws = wb.create_sheet('CountSelectedByAPDT')
                for e in CountSelectedByAPDT:
                    ws.append(list(e))
                ws = wb.create_sheet('CountOutcomePDT')
                for e in CountOutcomePDT:
                    ws.append(list(e))
        
                ws = wb.create_sheet(f'AgentPolicyPDTypeT_every{saveEvery}')
                for e in AgentPolicyPDTypeTe:
                    ws.append(list(e))
                ws = wb.create_sheet(f'CountPolicyPDTypeT_every{saveEvery}')
                for e in CountPolicyPDTypeTe:
                    ws.append(list(e))
                
                ws = wb.create_sheet(f'AgentPST_every{saveEvery}')
                for e in AgentPSTe:
                    ws.append(list(e))

                ws = wb.create_sheet(f'StatQPDavgT_every{saveEvery}')
                for e in StatQPDavgTe:
                    ws.append(list(e))
                ws = wb.create_sheet(f'StatQPDvarT_every{saveEvery}')
                for e in StatQPDvarTe:
                    ws.append(list(e))
                
                wb.save(f'{dirName}/_sim{sim:03d}.xlsx')
                wb.close()
                
                for i in range(simP.nAgent):
                    agents[i].save(dirName, ep)
        
                filePath1 = f'{dirName}/Ep{ep}_GlobalObjs.pickle'
                f01 = open(filePath1, 'wb')
                pickle.dump(GactionsPDT, f01)
                f01.close()
    
    print('completed', dirName1)
    return 'sim %d-%d' % (simStart, simEnd)

if __name__ == '__main__':
    # PS:DQN(Nm1->Nm1); PD:Q(1->2); n-step;
    # print(device)

    simP = SimParameters(nRound = 10,
                         # infoCat = 'local',
                         # infoCatP = '',
                         
                         # infoCat = 'global',
                         # infoCatP = '',

                         infoCat = 'local+o', # Observer Model
                         infoCatP = 1,
                         
                         gameName = 'PD3041',
                         gamePayoff = torch.tensor([[3, 0], [4, 1]], device=device),
                         
                         nAgent = 30,

                         interactionName = 'seqPS-PD',
                         
                         # algoName = 'Agent3072a',
                         algoName = 'Agent3072a2', # mutual update
                         agentParasD = {
                                        'nStep': (1, 'nStep'),
                                        'lrL': ([0.005, 0.005], 'lr'),
                                        'epsilonL': ([0.01, 0.01], 'eps'),
                                        'memorySizeL': ([160], 'memS'),
                                        'batchSizeL': ([32], 'batS'),
                                        'targetUpdateIntervalL': ([100], 'tarUI'),
                                        'n_hiddenPsL': ([256], 'nhidP')
                                       }
                        )

    
    dirPrefix = '.'
    
    algoStr = f'{simP.algoName}-'+ '-'.join([f'{v[1]}{v[0]}' for k,v in simP.agentParasD.items()])
    
    dirName1 = f'{dirPrefix}/data/{simP.gameName}/{simP.interactionName}_nR{simP.nRound}_{simP.infoCat}{simP.infoCatP}_{simP.gameName}_{algoStr}_nA{simP.nAgent}'
    print(dirName1)
    
    if not os.path.exists(f'{dirPrefix}/data/{simP.gameName}'):
        os.makedirs(f'{dirPrefix}/data/{simP.gameName}')
    if not os.path.exists(dirName1):
        os.makedirs(dirName1)

    simStart = 1
    simEnd = 20

    epStart = 0 # episode
    epEnd = 40000

    epSaveL = [40000]

    t1 = time.time()

    mainTrain(simP, dirName1, simStart, simEnd, epStart, epEnd, epSaveL)

    t2 = time.time()
    print('time: %.4f hours'%((t2-t1)/3600))
    print('done', datetime.datetime.now())




