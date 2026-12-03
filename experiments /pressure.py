from _utils import setup, save_data, save_figure

def run(cfg,rng): # call gasbox, return raw results (arrays)
def analyse(results,cfg): # turn results into numbers: means, errors, fit slopes
def plot(results, stats): # make the figure, return it
def main():
    cfg, rng =setup("configs/defualt.yaml")
    results=run(cfg,rng)
    stats= analyse(results,cfg)
    print(stats)
    save_data("",**results)
    save_figure(plot(results,stats),"")

if __name__ =="__main__":
    main()