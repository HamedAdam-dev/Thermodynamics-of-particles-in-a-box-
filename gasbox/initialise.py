def place_positions(n,box,radius,rng):
    """Random non-overlapping positions for n spheres inside the box."""
    pass
def maxwell_boltzman_velocities(n,mass,T,rng):
    """Draw n velocities from the Maxwell-Boltzmann distribution at temperature T
    
   rng: numpy random generator 
   returns an array of shape(n,3), m/s 
   """
    sigma = np.sqrt(K_B*T/np.asarray(mass,dtype=float))
    return rng.normal(0.0,1.0, size=(n,3)*np.reshape(sigma, (-1,1)))

    np.sum(np.sqrt(m/2*pi*K_b*t)np.exp(-m np.sum(vx**2)/2k_B*T))
def monoenergetic_velocities(n,speed,rng):
    pass
def remove_drift(velocity,mass):
    v_cm= np.sum(mass[:, None]*velocity, axis=0)/np.sum(mass)
    return velocity -v_cm

def initialise(cfg,rng):
    pass