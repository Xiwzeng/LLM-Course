import json
import random

with open('data_result.json', 'r', encoding='utf-8') as f:
    for lin in f:
        lin_dict = json.loads(lin)


entity_list = lin_dict['entity_list']
rel_list = lin_dict['rel_list']




random.shuffle(rel_list)
random.shuffle(entity_list)



rel_list = rel_list[:2000]


random.shuffle(entity_list)

with open('entity_data/train.txt', 'w', encoding='utf-8') as f1:
    with open('entity_data/eval.txt', 'w', encoding='utf-8') as f2:
        with open('entity_data/test.txt', 'w', encoding='utf-8') as f3:
            for i in range(len(entity_list)):
                for ll in entity_list[i]:
                    if i<400:
                        f2.write(ll+'\n')
                        f3.write(ll+'\n')
                    else:
                        f1.write(ll+'\n')

                if i < 400:
                    f2.write('\n')
                    f3.write('\n')
                else:
                    f1.write('\n')



with open('rel_data/train.txt', 'w', encoding='utf-8') as f1:
    with open('rel_data/test.txt', 'w', encoding='utf-8') as f2:
        with open('rel_data/dev.txt', 'w', encoding='utf-8') as f3:
            for i in range(len(rel_list)):
                if i <512:
                    f2.write(rel_list[i]+'\n')
                    f3.write(rel_list[i]+'\n')
                else:
                    f1.write(rel_list[i]+'\n')