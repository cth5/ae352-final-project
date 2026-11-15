#===========================================
# AE352 FINAL PROJECT
#===========================================

#IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import pandas as pd

#Baseline assumptions

target_mass = 2 #kg
g = 9.81 #m/s^2
target_weight = 2 * g
actual_battery_weight = 0.430 #kg, 21.5% of target mass
TWR = 2 #thrust to weight ratio, unitless, essentially a safety factor
        #this is needed for requirements that require the drone to move
target_thrust = TWR * target_weight
thrust_per_motor = target_thrust / 4
