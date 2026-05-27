"""
Monitor class to visualize and monitor Model behavior during inference.
Separate window that is communicated to using TCP.
"""

import pickle
import sys
import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets, QtNetwork

class ModelMonitor(QtWidgets.QWidget):
    def __init__(self, n_signals=10, history_length=60*2, n_cols=2, parent=None, model_name="Model"):
        super().__init__(parent)
        self.n_signals = n_signals
        self.history_length = history_length
        self.x_axis = np.arange(history_length)
        self.data_buffers = [np.zeros(history_length) for _ in range(n_signals)]

        # Setup layout and widget
        self.setWindowTitle(model_name)
        main_layout = QtWidgets.QVBoxLayout(self)

        self.graph_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.graph_widget)

        self.curves = []
        self.plots = []
        self.vlines = [[] for _ in range(n_signals)]
        signals = ["A", "B", "C", "D", "SC", "SW", "LEFT", "RIGHT", "UP", "DOWN"]
        signals_color = [(255,128,128),(128,128,255),(128,255,128),(196,196,196),(236,236,0),(203,76,203),(128,128,128),(128,128,128),(128,128,128),(128,128,128)]
        for i in range(n_signals):
            p = self.graph_widget.addPlot(title=signals[i])
            p.setYRange(0, 1)
            p.showGrid(x=True, y=True)

            # Add a permanent horizontal threshold line at 0.5
            hline = pg.InfiniteLine(pos=0.5, angle=0, pen=pg.mkPen('r', width=1))
            p.addItem(hline)

            curve = p.plot(self.x_axis, self.data_buffers[i],
                           pen=pg.mkPen(color=signals_color[i], width=2))
            self.curves.append(curve)
            self.plots.append(p)
            if (i + 1) % n_cols == 0:
                self.graph_widget.nextRow()

        bottom_layout = QtWidgets.QHBoxLayout()
        main_layout.addLayout(bottom_layout)

        # Left: Current Expert Head Label
        self.expert_label = QtWidgets.QLabel("Expert")
        font = self.expert_label.font()
        font.setPointSize(16)
        self.expert_label.setFont(font)
        bottom_layout.addWidget(self.expert_label)

        # Right: Sequence Number
        self.seq_num_label = QtWidgets.QLabel("Seq-N")
        font = self.seq_num_label.font()
        font.setPointSize(16)
        self.seq_num_label.setFont(font)
        bottom_layout.addWidget(self.seq_num_label)

        # Right: Sequence Number
        self.forward_time = QtWidgets.QLabel("F-Time")
        font = self.forward_time.font()
        font.setPointSize(16)
        self.forward_time.setFont(font)
        bottom_layout.addWidget(self.forward_time)

        self.setLayout(main_layout)

    @QtCore.pyqtSlot(tuple)
    def update_data(self, new_values):
        soft_preds = new_values[0]
        expert_label = new_values[1]
        seq_num = new_values[2]
        forward_time = new_values[3]

        # Add vertical in case its a new seq
        if seq_num == 1:
            for i, p in enumerate(self.plots):
                vline = pg.InfiniteLine(pos=(self.history_length - 1), angle=90, pen=pg.mkPen('w', width=1))
                p.addItem(vline)
                self.vlines[i].append(vline)

        # Update button signal graphs
        for i in range(self.n_signals):
            # Shift the data left and append the new value.
            self.data_buffers[i] = np.roll(self.data_buffers[i], -1)
            self.data_buffers[i][-1] = soft_preds[i]
            self.curves[i].setData(self.x_axis, self.data_buffers[i])

            # Update vlines
            new_vlines = []
            for vline in self.vlines[i]:
                new_x = vline.value() - 1
                if new_x < 0:
                    self.plots[i].removeItem(vline)
                else:
                    vline.setValue(new_x)
                    new_vlines.append(vline)
            self.vlines[i] = new_vlines

        # Update labels
        self.expert_label.setText(str(expert_label))
        self.seq_num_label.setText(str(seq_num))
        self.forward_time.setText(str(forward_time))


class TcpServer(QtCore.QObject):
    newData = QtCore.pyqtSignal(tuple)

    def __init__(self, port=10802, parent=None):
        super().__init__(parent)
        self.server = QtNetwork.QTcpServer(self)
        if not self.server.listen(QtNetwork.QHostAddress.Any, port):
            print(f"MONITOR: Unable to start the server on port {port}")
            sys.exit(1)
        self.server.newConnection.connect(self.handle_new_connection)
        self.client_socket = None
        self.buffer = ""
        print(f"MONITOR: Listening on port {port} for incoming data...")

    def handle_new_connection(self):
        if self.client_socket:
            # Already connected; you might want to reject or close the new connection.
            new_socket = self.server.nextPendingConnection()
            new_socket.disconnectFromHost()
            return
        self.client_socket = self.server.nextPendingConnection()
        self.client_socket.readyRead.connect(self.read_data)
        self.client_socket.disconnected.connect(self.handle_disconnection)
        print("MONITOR: Client connected.")

    def handle_disconnection(self):
        print("MONITOR: Client disconnected.")
        self.client_socket = None
        exit()

    def read_data(self):
        if not self.client_socket:
            return
        # (signals, expert_label, seq_num)
        data = self.client_socket.readAll().data()
        packet = pickle.loads(data)

        self.newData.emit(packet)


def main():
    app = QtWidgets.QApplication(sys.argv)

    # Create and show the real-time plot window.
    plot_window = ModelMonitor(n_signals=10, history_length=60*2, n_cols=2)
    plot_window.show()

    # Create TCPServer
    tcp_server = TcpServer(port=10802)
    tcp_server.newData.connect(plot_window.update_data)

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
