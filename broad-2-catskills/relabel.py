def relabel(label):
    if '_' in label:
        x,y = label.split('_')
        return f'{x[0:-1]}_{y}'
    else:
        return label[0:-1]