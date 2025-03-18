def class_of_barcode(barcode):
    try:
        (a,b,_) = barcode.decode().split('_')
        return a[0:-1]+'_'+b
    except:
        return 'DC'