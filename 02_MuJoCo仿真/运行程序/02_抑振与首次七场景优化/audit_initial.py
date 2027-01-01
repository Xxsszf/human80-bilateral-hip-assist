from walk import *
if __name__=='__main__':
    m=actor()
    sensor=Guard(1,'cpu')
    for key in ORDER:
        while psutil.virtual_memory().available<1250*1048576:
            check(120)
            time.sleep(10)
        e=build_env(key)
        dest=ROOT/'guarded'/key
        d=measure(e,m,sensor,'test')
        put(dest/'test.json',d)
        log('guarded',key,d['results'])
    log('guarded tests complete')