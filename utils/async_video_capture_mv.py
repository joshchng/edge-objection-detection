"""Grab the camera images in a asynchronous manner; version for MV camera models."""

import argparse
import ctypes
import logging
import os
import pickle
import sys
import threading
import time

import cv2
import numpy
#from PIL import Image

sys.path.append('/opt/mvIMPACT_Acquire/LanguageBindings/Python/Output/lib.linux-x86_64-3.8/')
from mvIMPACT import acquire
from mvIMPACT.Common import exampleHelper


#############################################
# copied from mvIMPACT_acquire exampleHelper:
#############################################

# Start the acquisition manually if this was requested(this is to prepare the driver for data capture and tell the device to 
def manuallyStartAcquisitionIfNeeded(pDev, fi):
    if pDev.acquisitionStartStopBehaviour.read() == acquire.assbUser:
        result = fi.acquisitionStart()
        if result != acquire.DMR_NO_ERROR:
            logging.warning("'FunctionInterface.acquisitionStart' returned with an unexpected result: " + str(result) + "(" + acquire.ImpactAcquireException.getErrorCodeAsString(result) + ")")

# Stop the acquisition manually if this was requested
def manuallyStopAcquisitionIfNeeded(pDev, fi):
    if pDev.acquisitionStartStopBehaviour.read() == acquire.assbUser:
        result = fi.acquisitionStop()
        if result != acquire.DMR_NO_ERROR:
            logging.warning("'FunctionInterface.acquisitionStop' returned with an unexpected result: " + str(result) + "(" + acquire.ImpactAcquireException.getErrorCodeAsString(result) + ")")
           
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

#######################################################
# end of mvIMPACT_acquire exampleHelper copied methods.
#######################################################


def mv_get_image_data(pRequest):
    """fetch image data from mv pRequest (buffer) and convert to cv2 compatible numpy ndarray.
    """
    cbuf = (ctypes.c_char * pRequest.imageSize.read()).from_address(int(pRequest.imageData.read()))
    channelType = numpy.uint16 if pRequest.imageChannelBitDepth.read() > 8 else numpy.uint8
    # TODO use 'frombuffer' instead? (deprecated warning)
    arr = numpy.fromstring(cbuf, dtype=channelType)
    h, w, c = pRequest.imageHeight.read(), pRequest.imageWidth.read(), pRequest.imageChannelCount.read()
    
    # should be: RGBx888Packed 4096x2176 but we get 4 channels (RGBA? where A==0 everywhere!)
    #logging.warning('got %s bytes. (== RGBx888Packed 4096x2176 ?)' % len(arr))
    #logging.warning('  4096x2176x3=%s x4=%s' % (4096 * 2176 * 3, 4096 * 2176 * 4))
    
    if len(arr) == h * w * (c + 1):  # current situation: we get a 4th channel with all 0s! (> bug!)
        arr.shape = h, w, c + 1
        channelCount = 4  # update value for later ref..
    elif len(arr) == h * w * c:
        arr.shape = h, w, c
    
    frame = arr[:,:,:3]  # just drop 4th ('A') channel for now
    # TODO check if we need to do BGR2RGB or even RGB2BGR 'conversion' [::-1]
    return frame


def fill_buffers(mv_video_capture):
    # TODO maybe mark as deprecated
    # TODO unclear why this was in the continous capture example. 
    # may be flushing existing buffers or just acquiring ~10 images internal to camera.. 
    # (number of camera internal buffers..)
    print("Filling / Flushing buffers (?)")
    i = -1
    # (sic) maybe to flush out pre-buffered frames?
    retcode = None
    while retcode is None or retcode == acquire.DMR_NO_ERROR:
        i += 1
        retcode = mv_video_capture.fi.imageRequestSingle()
        # time.sleep(0.001)
    print('  expected', acquire.DEV_NO_FREE_REQUEST_AVAILABLE)
    print('  flushed', i, 'old frames. Final retcode:', retcode, '(!=', acquire.DMR_NO_ERROR, ')')
    mv_video_capture.pPreviousRequest = None



class MVSyncVideoCaptureA:
    """Normal video capture but with the same methods as the ASyncVideoCapture."""

    def __init__(self, device_id):
        self.device_id = device_id
        
        self.started = False
        self.devMgr = None
        self.pDev = None
        
        self.frame_index = -1
        
        self.fi = None  # used in start/read
        self.statistics = None  # used in start/read
        self.pPreviousRequest = None  # used in start/read

    def find_camera(self, device_id):
        """Search for camera with given device_id.
        requires device manager to be present (and same throughout interaction)
        """
        assert self.devMgr is not None
        
        found = []
        # iterate over devices to find camera with given ID
        for i in range(self.devMgr.deviceCount()):
            pDev = self.devMgr.getDevice(i)
            did = str(pDev.serial.read())
            found.append((i, did))
            if device_id == did:
                logging.warning('Found mvCamera with matching serial %s' % device_id)
                logging.info('>> %s %s %s' % (pDev.serial.read(), pDev.product.read(), pDev.family.read()))
                return pDev

        if default_device == None and len(found) == 1:
            print('None - Argument. Using discovered device:', found[0], '.')
            devnr, devname = found[0]  # something like (0, 'GX11812')
            return self.devMgr.getDevice(devnr) # anyway should be equal to 0 (!)
        
        logging.error('No device found matching device_id: %s' % device_id)
        logging.warning('Discovered devices: %s', found)
        return None
    
    
    def start(self):
        """Initializes the video capture."""
        
        if self.started:
            print('[!] Asynchronous like video capturing has already been started.')
            return None # vs exception.. #raise RuntimeError()  # ?

        assert self.devMgr is None
        assert self.pDev is None
        
        try:
            self.devMgr = acquire.DeviceManager()  # used in find_camera, start, read
            
            self.pDev = self.find_camera(self.device_id)  # used in start, read
            if self.pDev is None:
                return None
            
            self.started = False
            self.frame_index = -1
            
            self.started = True
            
            # set inteface and start behavior ('user')
            if self.pDev.interfaceLayout.isValid:
                conditionalSetProperty(self.pDev.interfaceLayout, acquire.dilGenICam, True)
            if self.pDev.acquisitionStartStopBehaviour.isValid:
                conditionalSetProperty(self.pDev.acquisitionStartStopBehaviour, acquire.assbUser, True)
            
            # open device for capture
            self.pDev.open()
            self.fi = acquire.FunctionInterface(self.pDev)
            self.statistics = acquire.Statistics(self.pDev)
            
            print("Flushing buffers (?)")
            i = -1
            # (sic) maybe to flush out pre-buffered frames?
            retcode = None
            while retcode is None or retcode == acquire.DMR_NO_ERROR:
                i += 1
                retcode = self.fi.imageRequestSingle() 
                # time.sleep(0.001)
            print('  flushed', i, 'old frames. Final retcode:', retcode, '(!=', acquire.DMR_NO_ERROR, ')')
            self.pPreviousRequest = None
            
            manuallyStartAcquisitionIfNeeded(self.pDev, self.fi)
            
            self.frame_index = -1
            
            return self
        except:
            # FIXME catch more specific error! cannot just catch all!!
            print('...GOT AN ERROR...')
            return None
        

    def read(self):
        """ASyncVideoCapture.update()"""
        
        success, frame_index_number, frame = False, self.frame_index, None
        
        #grabbed, frame = self.video_capture.read()
        #if grabbed:
        #    self.frame_index += 1
        #return success, frame_index_number, current_frame_image_content (in BGR?)
        
        a = time.perf_counter()
        while 1:
            requestNr = self.fi.imageRequestWaitFor(1_000)  # <- milliseconds
            b = time.perf_counter()
            if not self.fi.isRequestNrValid(requestNr):
                print("imageRequestWaitFor failed (" + str(requestNr) + ", " + acquire.ImpactAcquireException.getErrorCodeAsString(requestNr) + ")")
            else:
                break
        print('  frame acquisition took (%4.4f):' % (b - a))
        
        pRequest = self.fi.getRequest(requestNr)
        if not pRequest.isOK:
            logging.warning('pRequest != isOK :: %s' % (pRequest.isOK))
            print('unclear error for request', requestNr)
            print(' ??? > ', acquire.ImpactAcquireException.getErrorCodeAsString(requestNr))
            
        else:
            frame = mv_get_image_data(pRequest)
            
            self.frame_index += 1
            success = True
            frame_index_number = self.frame_index
        
        if self.pPreviousRequest != None:
            self.pPreviousRequest.unlock()
        self.pPreviousRequest = pRequest
        self.fi.imageRequestSingle()
        
        return success, frame_index_number, frame  # (in BGR?)
            
    def update(self):
        """ASyncVideoCapture.update() like method."""
        pass

    def stop(self):
        """Mocks ASyncVideoCapture.stop() like method."""
        if self.pDev is not None and self.fi is not None:
            manuallyStopAcquisitionIfNeeded(self.pDev, self.fi)
        self.pDev = None
        self.devMgr = None
        self.fi = None
        self.statistics = None
        self.started = 0


class MVSyncVideoCaptureB:
    """Capture class for MatrixVision/Balluff Cameras.
    This version uses imageRequestSingle for testing of performance 
    (there are issues with continuous mode and delay between image pulls)

    some important keys for mv (properties)
    Camera/GenICam/AcquisitionControl/ExposureTime

    (just 'cuts out' the top left of the image...)
    Camera/GenICam/ImageFormatControl/Width
    Camera/GenICam/ImageFormatControl/Height

    Camera/GenICam/ImageFormatControl/BinningVertical
    Camera/GenICam/ImageFormatControl/BinningHorizontal

    Camera/GenICam/AcquisitionControl/ExposureAuto

    """

    def __init__(self, device_id):
        self.device_id = device_id
        
        self.started = False
        self.devMgr = None
        self.pDev = None
        
        self.frame_index = -1
        
        self.fi = None  # used in start/read
        self.statistics = None  # used in start/read
        self.pPreviousRequest = None  # used in start/read

    def find_camera(self, device_id):
        """Search for camera with given device_id.
        requires device manager to be present (and same throughout interaction)
        """
        assert self.devMgr is not None
        
        found = []
        # iterate over devices to find camera with given ID
        for i in range(self.devMgr.deviceCount()):
            pDev = self.devMgr.getDevice(i)
            did = str(pDev.serial.read())
            found.append((i, did))
            if device_id == did:
                logging.warning('Found mvCamera with matching serial %s' % device_id)
                logging.info('>> %s %s %s' % (pDev.serial.read(), pDev.product.read(), pDev.family.read()))
                return pDev

        if (device_id is None or str(device_id).lower() in ['auto']) and len(found) == 1:
            print('None - Argument. Using discovered device:', found[0], '.')
            devnr, devname = found[0]  # something like (0, 'GX11812')
            return self.devMgr.getDevice(devnr) # anyway should be equal to 0 (!)
        
        logging.warning('Discovered devices: %s', found)
        logging.error('No device found matching device_id: %s' % device_id)
        return None
    
    
    def start(self):
        """Initializes the video capture."""
        
        if self.started:
            print('[!] Asynchronous like video capturing has already been started.')
            return None # vs exception.. #raise RuntimeError()  # ?

        assert self.devMgr is None
        assert self.pDev is None
        
        try:
            self.devMgr = acquire.DeviceManager()  # used in find_camera, start, read
            self.pDev = self.find_camera(self.device_id)  # used in start, read
            
            if self.pDev is None:
                return None
            
            self.started = False
            self.frame_index = -1
            
            self.started = True
            
            # set inteface and start behavior ('user')
            if self.pDev.interfaceLayout.isValid:
                conditionalSetProperty(self.pDev.interfaceLayout, acquire.dilGenICam, True)
            if self.pDev.acquisitionStartStopBehaviour.isValid:
                conditionalSetProperty(self.pDev.acquisitionStartStopBehaviour, acquire.assbUser, True)
            
            # open device for capture
            self.pDev.open()
            self.fi = acquire.FunctionInterface(self.pDev)
            self.statistics = acquire.Statistics(self.pDev)
            
            if False:
                # this may cause the device to be opened?
                ac = acquire.AcquisitionControl(self.pDev)
                #ac.exposureTime.write(42) # value is in nanoseconds
                ac.exposureAuto.writeS("Continuous")  # make sure its on auto exposure (even though it didn't have any effects yet)
            
            
            self.frame_index = -1
            
            return self
        except Exception as e2:
            # FIXME catch more specific error! cannot just catch all!!
            print('...GOT AN ERROR... device likely opened by other process')
            print("this? - -1005 in it? then other process has opened the devie >>", type(e2))
            print("  >> ", e2)
            raise
            return None
        

    def read(self):
        """ASyncVideoCapture.update()"""
        
        success, frame_index_number, frame = False, self.frame_index, None
        
        a = time.perf_counter()
        
        retcode = self.fi.imageRequestSingle()
        if retcode != acquire.DMR_NO_ERROR:
            logging.error('could not get image with imageRequestSingle()')
            raise RuntimeError('imageRequestSingle() failed?')
        #print("imageRequestSingle retcode:", retcode)
        manuallyStartAcquisitionIfNeeded(self.pDev, self.fi)
            
        for i in range(20):  # at most 2 s total wait time.
            # repeatedly wait for at most 100 ms.
            #print('imageRequestWaitFor..', i, ' ...... =!?!?!?!?')
            requestNr = self.fi.imageRequestWaitFor(100)  # cpp example code says milliseconds!
            # TODO are we sure we can safely call this function multiple times? (e.g. when we run into a timeout or something)
            b = time.perf_counter()  # keep track of total elapsed time since start.
            #print(' >> currenct request:', requestNr)
            if not self.fi.isRequestNrValid(requestNr):
                #print(i, "- imageRequestWaitFor failed (" + str(requestNr) + ", " + acquire.ImpactAcquireException.getErrorCodeAsString(requestNr) + ")")
                continue
            else:
                #print('request valid.')
                break
        
        #print('waited for', i, 'cycles. total time: (%4.4fs):' % (b - a))
        manuallyStopAcquisitionIfNeeded(self.pDev, self.fi)
        
        pRequest = self.fi.getRequest(requestNr)
        if not pRequest.isOK:
            logging.warning('pRequest != isOK :: %s' % (pRequest.isOK))
            print('unclear error for request', requestNr, acquire.ImpactAcquireException.getErrorCodeAsString(requestNr))
        else:
            frame = mv_get_image_data(pRequest)
            pRequest.unlock()  # mark/release buffer for reuse
            
            self.frame_index += 1
            success = True
            frame_index_number = self.frame_index
        
            print('Frame. waited for', i, 'cycles. total time: (%4.4fs):' % (b - a), frame.shape)

        return success, frame_index_number, frame  # (in BGR?)
            
    def update(self):
        """ASyncVideoCapture.update() like method."""
        pass

    def stop(self):
        """Mocks ASyncVideoCapture.stop() like method."""
        self.pDev = None
        self.devMgr = None
        self.fi = None
        self.statistics = None
        self.started = 0


# name/version for export
MVSyncVideoCapture = MVSyncVideoCaptureB


if __name__ == '__main__':
    # testing code to run from console directly
    
    default_device = os.environ.get('MVDEVICE', None)
    
    parser = argparse.ArgumentParser(description='Testing MV capturing.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('mvdevice', nargs='?', default=default_device, help='MV camera device ID.')
    parser.add_argument('--pngout', default=None, help='filename to store a single captured frame and exit.')
    parser.add_argument('--numframes', default=1, help='Number of frames to try to capture before exiting.')
    parser.add_argument('--overwrite', default=None, type=bool, help='Automatically overwrite existing file if present?.')
    parser.add_argument('--sleep', default=0.0, type=float, help='Sleep time between frames.')
    
    args = parser.parse_args()
    args.numframes = float(args.numframes)
    
    #cap = MVSyncVideoCaptureA(args.mvdevice)
    cap = MVSyncVideoCaptureB(args.mvdevice)
    
    cnt = 0
    
    interact_override = None
    
    ret = cap.start()
    if ret is None:
        print('could not start..')
    else:
        t_fps_start = time.perf_counter()
        while cnt < args.numframes:
            cnt += 1
            succ, index, frame = cap.read()
            t_fps_now = time.perf_counter()
            fps = cnt / (t_fps_now - t_fps_start)
            print(succ, index, '\t', 'fps=(%s)' % (fps,), '\t', frame.shape)
            print('  ', frame.min(), frame.mean(), frame.max())  # some image stats to see if they change (adapt/noise)
            
            
            #fn = 'frame.pkl'
            #with open(fn, 'wb') as f:
            #    pickle.dump(frame, f)
            
            if args.pngout is not None:
                if os.path.exists(args.pngout) and not args.overwrite and interact_override is None:
                    interact_override = input('file exists. overwrite?: ').lower() in ['y','yes']
                
                if not os.path.exists(args.pngout) or args.overwrite or interact_override:
                    retval = cv2.imwrite(args.pngout, frame)
                    print('wrote', args.pngout, retval)
            time.sleep(args.sleep)
    print('done.')
    
