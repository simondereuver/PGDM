import numpy as np
import math
import scipy

# Submarine
MASS = 500000 #(500 kg)
LENGTH = 50 #m
HEIGHT = 10 #m (also it's width)
MAX_ACC = 0.1 #m/s^2
MAX_ROT_ACC = 1
START_VELOCIY = np.array([0,0])

#Water
FLUID_DENSITY = 1
WATER_VELOCITY = np.array([-1,1])

#Interactions
DRAG_COEF = 0.04 #this was gotten from wikipedia, for streamlined body (which is most similar to a sub)
def mass_to_grams(mass):
    return mass*1000

def calc_total_velocity(water_v, sub_v):
    return np.add(water_v, sub_v)
def drag_formula(water_v, sub_v, area):
    #Fd​=​ρu2cd​A/2
    u = calc_total_velocity(water_v, sub_v)
    #print(u)
    #print(FLUID_DENSITY * np.square(u) * DRAG_COEF * area / 2)
    return FLUID_DENSITY * u[0]**2 * DRAG_COEF * area / 2, FLUID_DENSITY * u[1]**2 * DRAG_COEF * area / 2

if __name__ == "__main__":
    speed = START_VELOCIY
    counter = 0
    acc = np.array([0.1,0])
    #while((MASS * MAX_ACC - drag_formula(speed, 5))/MASS > 0.01):
    #   # print(counter)
    #    print((MASS * MAX_ACC - drag_formula(speed, 5))/MASS)
    #    speed += (MASS * MAX_ACC - drag_formula(speed, 5))/MASS
    #    counter += 1
    for _ in range(10):
        speed = np.add(speed, (MASS * acc - drag_formula(WATER_VELOCITY, speed, 5))/MASS)
        print(speed)