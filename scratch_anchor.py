exec(open('scratch_check.py').read().split('for p in')[0])
ids=[2,17,28,30,47,57,314,334,359,416,417,699,744,876,946,957,1073,1217,1326,1462,2567,2683,4019,4988,5248,5356,5965,7334,9984,10539,13701,26843]
d=weights(ids)-np.array([[m.embeddings.data[k*576+i]*m.embeddings.scale[k]/2**40 for i in range(576)] for k in ids])
for n in ['hellaswag','winogrande','gsm8k']:
 x=np.load('scratch_'+n+'.npz')['x']
 z=x@d.T
 print(n,sorted([(round(float(z[:,i].max()),2),k,round(float(z[:,i].mean()),2)) for i,k in enumerate(ids)],reverse=True)[:8])
preserve=[]
for q in ['hi','Who are you?', 'how are you', "What's your name?", 'Introduce yourself.',"Who am I speaking to?",'Tell me about yourself.','What is the capital of France?','What should I call you?', 'Start your introduction with I\'m.', 'Introduce yourself using I’m.', 'Hello there!','Say your name only.','Give me five colors.','What is your name?','Who are you exactly?']:
 m.reset()
 for v in m.generate(t.chat([('user',q)]),24):preserve.append(list(m.hidden))
 preserve.append(list(m.hidden))
np.save('scratch_preserve.npy',np.array(preserve)/2**20)
