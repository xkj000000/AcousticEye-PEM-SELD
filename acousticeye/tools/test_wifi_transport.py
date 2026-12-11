"""Wi-Fi byte stream, authentication, telemetry and USB provisioning tests."""
import contextlib
import io
import json
import random
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, MagicMock
import zlib

from configure_wifi import wifi_command
from fault_pipeline import command_packet
from record_wav import StreamParser, TYPE_RAW, TYPE_DIRECTION, TYPE_RAW_DELTA, decode_delta_raw
from wifi_transport import SocketDevice, load_wifi_config, ACK_PULSE

TOKEN = 'a1'*32


@contextlib.contextmanager
def local_server(handler):
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    listener.settimeout(3)
    errors = []
    def run():
        try:
            client, _ = listener.accept()
            with client:
                client.settimeout(3)
                handler(client)
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        thread.join(4)
        listener.close()
        if thread.is_alive():
            raise AssertionError('test server did not finish')
        if errors:
            raise errors[0]


def receive_line(client):
    line = bytearray()
    while not line.endswith(b'\n'):
        data = client.recv(1)
        if not data:
            break
        line.extend(data)
    return bytes(line)


def framed(kind, seq, payload):
    return b'\xa5\x5a'+struct.pack('<HBH', seq, kind, len(payload))+payload


def delta_fixture(samples,index=256):
    """Independent wire fixture implementing the packet specification."""
    data=bytearray(struct.pack('<Q',index));previous=[0]*4;older=[0]*4
    for n,sample in enumerate(samples):
        ch=n%4;delta=sample-2*previous[ch]+older[ch]
        if -127<=delta<=127:data.append(delta+127)
        else:data.extend(b'\xff'+struct.pack('<h',sample))
        older[ch],previous[ch]=previous[ch],sample
    return bytes(data)+struct.pack('<I',zlib.adler32(data))


class LosslessWireTests(unittest.TestCase):
    def test_extremes_and_independent_channel_predictors_are_bit_exact(self):
        cases=[[0]*1024,[32767,-32768,127,-127]*256,
               [((n//4)*30 if n%4==0 else -(n//4)*20) for n in range(1024)]]
        rng=random.Random(123)
        cases.append([rng.randrange(-32768,32768) for _ in range(1024)])
        for samples in cases:
            body=struct.pack('<Q',256)+struct.pack('<1024h',*samples)
            expected=body+struct.pack('<I',zlib.adler32(body))
            self.assertEqual(decode_delta_raw(delta_fixture(samples)),expected)

    def test_compressed_frames_normalize_to_existing_raw_protocol(self):
        samples=[(n//4)*(n%4+1)-400 for n in range(1024)]
        compressed=delta_fixture(samples)
        self.assertLess(len(compressed),2060)
        parser=StreamParser();wire=framed(TYPE_RAW_DELTA,7,compressed)
        output=[]
        for i in range(0,len(wire),17):output.extend(parser.feed(wire[i:i+17]))
        self.assertEqual(len(output),1);self.assertEqual(output[0][:2],(TYPE_RAW,7))
        self.assertEqual(struct.unpack('<1024h',output[0][2][8:-4]),tuple(samples))
        self.assertEqual(parser.compressed_frames,1)
        self.assertEqual(parser.wire_audio_bytes,len(wire))

    def test_corrupt_truncated_trailing_and_overflow_packets_are_rejected(self):
        good=delta_fixture([0]*1024)
        for body in (good[:10],good[:-5],good[:-4]+b'\x7f',
                     struct.pack('<Q',0)+bytes([254])*1024):
            payload=body+struct.pack('<I',zlib.adler32(body))
            with self.assertRaises(ValueError):decode_delta_raw(payload)
        bad=bytearray(good);bad[-5]^=1
        parser=StreamParser()
        output=parser.feed(framed(TYPE_RAW_DELTA,1,bad)+framed(TYPE_RAW_DELTA,2,good))
        self.assertEqual(len(output),1);self.assertEqual(output[0][1],2)


class WifiTests(unittest.TestCase):
    def test_connect_timeout_identifies_address_and_refresh_action(self):
        device=SocketDevice('10.1.2.3',3333,TOKEN)
        with patch('wifi_transport.socket.create_connection',side_effect=TimeoutError('timed out')):
            with self.assertRaises(ConnectionError) as caught:device.open()
        self.assertIn('10.1.2.3:3333',str(caught.exception))
        self.assertIn('刷新板子 IP',str(caught.exception))
        self.assertNotIn(TOKEN,str(caught.exception))
        self.assertFalse(device.is_open)

    def test_handshake_timeout_closes_socket_and_explains_phase(self):
        connection=MagicMock()
        connection.recv.side_effect=socket.timeout('timed out')
        device=SocketDevice('10.1.2.3',3333,TOKEN)
        with patch('wifi_transport.socket.create_connection',return_value=connection):
            with self.assertRaises(TimeoutError) as caught:device.open()
        connection.close.assert_called_once()
        self.assertIn('握手超时',str(caught.exception))
        self.assertNotIn(TOKEN,str(caught.exception))
        self.assertFalse(device.is_open)

    def test_receive_ack_pulse_is_a_no_reply_command(self):
        def server(client):
            self.assertEqual(receive_line(client),('AUTH '+TOKEN+'\n').encode())
            client.sendall(b'OK AE1\n')
            client.sendall(b'X')
            self.assertEqual(receive_line(client),ACK_PULSE)
            self.assertEqual(ACK_PULSE,command_packet(0,'KEEPALIVE'))
        with local_server(server) as port:
            device=SocketDevice('127.0.0.1',port,TOKEN)
            device.open()
            device.ack_pulse_interval=.001
            device.last_ack_pulse=time.monotonic()-1
            try:
                self.assertEqual(device.read(1),b'X')
                self.assertEqual(device.ack_pulses,1)
            finally:device.close()

    def test_concurrent_control_and_ack_writes_cannot_interleave(self):
        class SlowSocket:
            def __init__(self):self.data=bytearray()
            def sendall(self,data):
                middle=len(data)//2
                self.data.extend(data[:middle]);time.sleep(.01);self.data.extend(data[middle:])
        device=SocketDevice('unused',3333,TOKEN)
        device.socket=SlowSocket()
        threads=[threading.Thread(target=device.write,args=(x,)) for x in (b'A'*64,b'B'*64)]
        for thread in threads:thread.start()
        for thread in threads:thread.join(2)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertIn(bytes(device.socket.data),(b'A'*64+b'B'*64,b'B'*64+b'A'*64))

    def test_buffered_receiver_drains_all_wire_bytes_before_reporting_disconnect(self):
        payload = bytes(range(256)) * 4096
        sent = threading.Event()

        def server(client):
            self.assertEqual(receive_line(client), ('AUTH '+TOKEN+'\n').encode())
            client.sendall(b'OK AE1\n')
            client.sendall(payload)
            sent.set()

        with local_server(server) as port:
            device = SocketDevice('127.0.0.1', port, TOKEN, buffer_bytes=2*1024*1024)
            device.ack_pulse_interval = 0
            device.open()
            try:
                self.assertTrue(sent.wait(2))
                received = bytearray()
                with self.assertRaises(ConnectionError) as failure:
                    while True:
                        received.extend(device.read(3072))
                self.assertEqual(received, payload)
                self.assertEqual(failure.exception.wifi_operation, 'read_audio')
                self.assertGreater(device.receive_queue_peak_bytes, 0)
            finally:
                device.close()
            self.assertFalse(device.is_open)

    def test_buffered_receiver_keeps_audio_when_a_keepalive_write_fails(self):
        def server(client):
            self.assertEqual(receive_line(client), ('AUTH '+TOKEN+'\n').encode())
            client.sendall(b'OK AE1\n')
            time.sleep(.1)
            client.sendall(b'captured')
            time.sleep(.2)

        with local_server(server) as port:
            device = SocketDevice('127.0.0.1', port, TOKEN, buffer_bytes=16384)
            device.ack_pulse_interval = .001
            with patch.object(device,'write',side_effect=ConnectionResetError('test')):
                device.open()
                try:
                    data = b''
                    for _ in range(10):
                        data += device.read(20)
                        if data:
                            break
                    self.assertEqual(data,b'captured')
                    with self.assertRaises(ConnectionResetError) as failure:
                        device.read(20)
                    self.assertEqual(failure.exception.wifi_operation, 'send_keepalive')
                finally:
                    device.close()

    def test_queued_audio_before_boot_start_does_not_create_short_session(self):
        from record_sources import main
        from record_wav import TYPE_START,TYPE_END
        from test_sources import packet
        device=MagicMock(port='fake',is_open=True)
        device.read.side_effect=[packet(1,256*400),framed(TYPE_START,2,b''),
                                 packet(3,0),framed(TYPE_END,4,b''),KeyboardInterrupt()]
        session=MagicMock(expected=0)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            config=Path(folder)/'storage.json';config.write_text('{"enabled": false}')
            with patch('sys.argv',['record_sources','--wifi','--dir',folder,'--storage-config',str(config)]), \
                 patch('record_sources.load_wifi_config',return_value=dict(host='127.0.0.1',token=TOKEN)), \
                 patch('record_sources.SocketDevice',return_value=device), \
                 patch('record_sources.Session',return_value=session) as factory:
                main()
            factory.assert_called_once()
            session.feed.assert_called_once()
            self.assertEqual(session.feed.call_args.args[0],0)
            session.close.assert_called_once_with('boot_stop')

    def test_audio_direction_and_command_share_authenticated_stream(self):
        raw = struct.pack('<Q', 0)+bytes(2048)
        raw += struct.pack('<I', zlib.adler32(raw))
        direction = struct.pack('<Q7f', 256, 37.5, .1, .2, .3, .4, 2.5, -1.5)
        direction += struct.pack('<I', zlib.adler32(direction))
        wire = framed(TYPE_RAW, 1, raw)+framed(TYPE_DIRECTION, 2, direction)
        command = command_packet(3, 'MASK 000000100 5000')
        def server(client):
            self.assertEqual(receive_line(client), ('AUTH '+TOKEN+'\n').encode())
            client.sendall(b'OK AE1\n')
            self.assertEqual(receive_line(client), command)
            for index in range(0, len(wire), 17):
                client.sendall(wire[index:index+17])
        with local_server(server) as port:
            device = SocketDevice('127.0.0.1', port, TOKEN)
            device.open()
            self.assertEqual(device.write(command), len(command))
            parser = StreamParser()
            frames = []
            while len(frames)<2:
                frames.extend(parser.feed(device.read(119)))
            device.close()
        self.assertEqual([f[0] for f in frames], [TYPE_RAW, TYPE_DIRECTION])
        self.assertAlmostEqual(struct.unpack('<Q7f', frames[1][2][:-4])[1], 37.5)

    def test_rejected_authentication_does_not_open_stream(self):
        def server(client):
            receive_line(client)
        with local_server(server) as port:
            device = SocketDevice('127.0.0.1', port, TOKEN)
            with self.assertRaises(ConnectionError):
                device.open()
            self.assertFalse(device.is_open)

    def test_idle_failure_is_explicit(self):
        def server(client):
            receive_line(client)
            client.sendall(b'OK AE1\n')
            time.sleep(.3)
        with local_server(server) as port:
            device = SocketDevice('127.0.0.1', port, TOKEN, idle_timeout=.05)
            device.open()
            with self.assertRaises(ConnectionError):
                device.read(100)
            device.close()

    def test_corrupted_direction_frame_is_not_accepted(self):
        payload = struct.pack('<Q7f', 256, -1, 0, 0, 0, 0, 0, 0)
        payload += struct.pack('<I', zlib.adler32(payload))
        valid = framed(TYPE_DIRECTION, 7, payload)
        broken = bytearray(valid)
        broken[20] ^= 1
        frames = StreamParser().feed(bytes(broken)+valid)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][1], 7)

    def test_utf8_provisioning_roundtrip_and_bounds(self):
        body = wifi_command('无风', 'test-password', TOKEN)
        _, ssid, password, token = body.split()
        self.assertEqual(bytes.fromhex(ssid).decode(), '无风')
        self.assertEqual(bytes.fromhex(password).decode(), 'test-password')
        self.assertEqual(token, TOKEN)
        self.assertIn(' - ', wifi_command('open-network', '', TOKEN))
        for ssid, password in (('', 'test-password'), ('x'*33, 'test-password'), ('network', 'short')):
            with self.assertRaises(ValueError):
                wifi_command(ssid, password, TOKEN)

    def test_local_connection_config_needs_token_and_ip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'wifi_config.local.json'
            path.write_text(json.dumps(dict(host='192.168.1.9', token=TOKEN, port=3333)))
            self.assertEqual(load_wifi_config(path)['host'], '192.168.1.9')
            path.write_text(json.dumps(dict(host='192.168.1.9', token='bad')))
            with self.assertRaises(ValueError):
                load_wifi_config(path)


if __name__=='__main__':
    unittest.main()
