'''
Demonstrate how environmnet gives reward & penalty based on action performed by an agent.
Agent is required to reach position 4 from 0. In environment, provide reward according to following conditions:
Valid Movement: -1, Invalid Movement: -5, Reaching Goal: +10
'''
state=0
goal=4
total_rewards=0
while state!=goal:
    print("Current State:",state)
    action=input("Enter Left/Right:").lower()
    reward=-1
    if action=="left" and state>0:
        state-=1
    elif action=="right" and state<4:
        state+=1
    else:
        reward=-5
    if state==goal:
        reward=10
    total_rewards+=reward
    print("Action:",action)
    print("Reward:",reward)
    print("New State:",state)
print("Goal State reached")
print("Cumulative Reward:",total_rewards)
