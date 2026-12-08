
class GridWorld:

    def __init__(self):
        #grid size
        self.n_rows = 6
        self.n_columns = 6
        #special boxes
        self.start_row, self.start_col = 3, 0
        self.goal_row, self.goal_col = 0, 5
        self.start = self.start_row * self.n_columns + self.start_col 
        self.goal = self.goal_row * self.n_columns + self.goal_col 
        #limit of an episod
        self.max_steps = 200 #cf background doc 
        #utilities for the Q table
        self.n_states = self.n_rows * self.n_columns #36
        self.n_actions = 4
        self.moves = {
            #effect of each action: (row change, column change)
            #N,E,S,W = 0,1,2,3
            0: (-1,0), #N
            1: (0, +1), #E
            2: (+1, 0), #S
            3: (0, -1) #W
        }
        #current pos
        self.pos = None
        self.steps_count = 0


    def reset(self):
        #starts a new episode, so the agent goes back on the start cell
        self.pos = self.start
        self.steps_count = 0
        return self.pos


    def step(self, action):

        #conveys self.pos number to (row, col)
        row_pos, col_pos = divmod(self.pos, self.n_columns)

        #get the move
        move_row, move_col = self.moves[action] 
        #add the move
        row_pos += move_row
        col_pos += move_col

        #verif to stay in the grid
        row_pos = min(max(row_pos, 0), self.n_rows - 1)
        col_pos = min(max(col_pos, 0), self.n_columns - 1)

        #from (row,col) to pos
        self.pos = row_pos * self.n_columns + col_pos

        #update 
        self.steps_count+=1

        #end 
        goal_reached = (self.pos == self.goal)
        truncated = (self.steps_count >= self.max_steps)

        #reward
        if goal_reached:
            reward = 100
        else:
            reward = -1

        #respect convention of Gymnasium which is (state, reward, end, cut)
        return self.pos, reward, goal_reached, truncated

        
    