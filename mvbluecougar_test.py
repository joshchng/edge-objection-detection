"""based on MV's /apps/Python/ContinuousStorage python script.

TODO refactor to be called as library
TODO include into object_detection.py

"""

import sys
sys.path.append('/opt/mvIMPACT_Acquire/LanguageBindings/Python/Output/lib.linux-x86_64-3.8/')

from mvIMPACT import acquire
from mvIMPACT.Common import exampleHelper
import ctypes
from PIL import Image
import numpy
import logging
import time
import pickle


# copied from exampleHelper:
# Start the acquisition manually if this was requested(this is to prepare the driver for data capture and tell the device to 
def manuallyStartAcquisitionIfNeeded(pDev, fi):
    if pDev.acquisitionStartStopBehaviour.read() == acquire.assbUser:
        result = fi.acquisitionStart()
        if result != acquire.DMR_NO_ERROR:
            logging.warning("'FunctionInterface.acquisitionStart' returned with an unexpected result: " + str(result) + "(" + ImpactAcquireException.getErrorCodeAsString(result) + ")")

# Stop the acquisition manually if this was requested
def manuallyStopAcquisitionIfNeeded(pDev, fi):
    if pDev.acquisitionStartStopBehaviour.read() == acquire.assbUser:
        result = fi.acquisitionStop()
        if result != acquire.DMR_NO_ERROR:
            logging.warning("'FunctionInterface.acquisitionStop' returned with an unexpected result: " + str(result) + "(" + ImpactAcquireException.getErrorCodeAsString(result) + ")")
           
def supportsValue(prop, value):
    if prop.hasDict:
        validValues = []
        prop.getTranslationDictValues(validValues)
        return value in validValues
    if prop.hasMinValue and prop.getMinValue() > value:
        return False
    if prop.hasMaxValue and prop.getMaxValue() < value:
        return False
    return True
            
def conditionalSetProperty(prop, value, boSilent=False):
    if prop.isValid and prop.isWriteable and supportsValue(prop, value):
        prop.write(value)
        if boSilent == False:
            logging.info("Property '" + prop.name() + "' set to '" + prop.readS() + "'.")
#end of exampleHelper copied code.

if __name__ == '__main__':
    # sample output from MV tools:
    #   "[0]: GX046546 (mvBlueCOUGAR-X109bC-POEI, mvBlueCOUGAR, interface layout: GenICam, acquisition start/stop behaviour: User)"
    cam_serial = 'GX046546' if len(sys.argv) < 2 else sys.argv[1]

    devMgr = acquire.DeviceManager()
    devCount = devMgr.deviceCount()
    
    logging.warning('number of devices found: %s' % devCount)
    
    boSilent = False
    boAutomaticallyUseGenICamInterface = True
    for i in range(devCount):
    
        logging.warning('iterating devices.., #%s' % i)
        pDev = devMgr.getDevice(i)
        
        logging.warning("  serial " + str(pDev.serial.read()))   # e.g. 'GX046546'
        logging.warning("  product" + str(pDev.product.read()))  # e.g. 'mvBlueCOUGAR-X109bC-POEI'
        logging.warning("  family " + str(pDev.family.read()))   # e.g. 'mvBlueCOUGAR'
        
        if pDev.interfaceLayout.isValid:
            if boAutomaticallyUseGenICamInterface == True:
                conditionalSetProperty(pDev.interfaceLayout, acquire.dilGenICam, boSilent)
            logging.warning("  interface layout: " + str(pDev.interfaceLayout.readS()))  # e.g. 'GenICam'
        if pDev.acquisitionStartStopBehaviour.isValid:
            conditionalSetProperty(pDev.acquisitionStartStopBehaviour, acquire.assbUser, boSilent)
            logging.warning("  acquisition start/stop behaviour: " + str(pDev.acquisitionStartStopBehaviour.readS()))  # e.g. 'User'
        if pDev.isInUse:
            logging.error("!!! CAMERA ALREADY IN USE !!!")
        
        if cam_serial == str(pDev.serial.read()):
            logging.warn(' SUCCESS, found matching camera by serial %s' % cam_serial)
            logging.warn('   (%s)' % pDev.serial.read())
            break  # found target device (by serial)
    else:
        pDev = None  # in case devCount == 0 / no devices could be listed
    
    if pDev == None:
        logging.error('could not conect to any device..')
        raise ValueError('No device found matching cam_id: %s' % cam_serial)
    
    pDev.open()

    fi = acquire.FunctionInterface(pDev)
    statistics = acquire.Statistics(pDev)

    while fi.imageRequestSingle() == acquire.DMR_NO_ERROR:  # (SIC) this looks like infinite loop to me -.- 
        print("Buffer queued")
        time.sleep(0.100)  # do not super-spam here.. 
    pPreviousRequest = None

    manuallyStartAcquisitionIfNeeded(pDev, fi)

    framesToCapture = 100  # lets see if things change over time..
    
    for i in range(framesToCapture):
        try:
            requestNr = fi.imageRequestWaitFor(10000)
            if fi.isRequestNrValid(requestNr):
                pRequest = fi.getRequest(requestNr)
                if pRequest.isOK:
                    if i%100 == 0:
                        print("Info from " + pDev.serial.read() +
                                 ": " + statistics.framesPerSecond.name() + ": " + statistics.framesPerSecond.readS() +
                                 ", " + statistics.errorCount.name() + ": " + statistics.errorCount.readS() +
                                 ", " + statistics.captureTime_s.name() + ": " + statistics.captureTime_s.readS())

                    cbuf = (ctypes.c_char * pRequest.imageSize.read()).from_address(int(pRequest.imageData.read()))
                    channelType = numpy.uint16 if pRequest.imageChannelBitDepth.read() > 8 else numpy.uint8
                    # TODO use 'frombuffer' instead?
                    arr = numpy.fromstring(cbuf, dtype=channelType)
                    h, w, c = pRequest.imageHeight.read(), pRequest.imageWidth.read(), pRequest.imageChannelCount.read()
                    # compare: RGBx888Packed 4096x2176
                    logging.warning('got %s bytes. (== RGBx888Packed 4096x2176 ?)' % len(arr))
                    logging.warning('  4096x2176x3=%s x4=%s' % (4096 * 2176 * 3, 4096 * 2176 * 4))
                    logging.warning(4096 * 2176 * 3 == len(arr))
                    logging.warning(4096 * 2176 * 4 == len(arr))
                    
                    try:
                        arr.shape = h, w, c
                    except:
                        logging.warning('wrong number of channels? (not 3?) %s %s %s', (h,w,c), h*w*c, len(arr))
                        try:
                            arr.shape = h, w, c + 1
                            channelCount = 4  # lol
                        except:
                            logging.warning('STILL wrong number of channels? (not even 4?) %s %s %s', (h,w,c+1), h*w*(c+1), len(arr))
                    
                    print(i)
                    print(arr.mean())
                    print(arr.min(), arr.max(), arr.std())
                    
                    if channelCount == 1:
                        img = Image.fromarray(arr)
                    else:
                        img = Image.fromarray(arr, 'RGBA' if channelCount > 3 else 'RGB')
                    if i >= framesToCapture - 5:
                        with open("%s.pkl" % time.time(), 'wb') as fn:
                            pickle.dump(arr, fn)
                    
                if pPreviousRequest != None:
                    pPreviousRequest.unlock()
                pPreviousRequest = pRequest
                fi.imageRequestSingle()
            else:
                print("imageRequestWaitFor failed (" + str(requestNr) + ", " + acquire.ImpactAcquireException.getErrorCodeAsString(requestNr) + ")")
        except KeyboardInterrupt:
            logging.warning('aborted.')
            break
    manuallyStopAcquisitionIfNeeded(pDev, fi)





