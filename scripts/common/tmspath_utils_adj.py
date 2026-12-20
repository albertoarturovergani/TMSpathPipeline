import mne
import numpy as np

from PyQt5 import QtGui
from PyQt5.QtWidgets import QApplication, QWidget, QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QStackedWidget, QLabel, QListWidget, QListWidgetItem, QLineEdit, QShortcut, QFileDialog
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
# matplotlib.pyplot.ion()

from mpl_toolkits.axes_grid1 import make_axes_locatable

import seaborn as sns
sns.set_theme('paper', 'whitegrid', 'deep')

import sys
from mne.time_frequency import psd_array_multitaper

import plotly.graph_objs as go

qt_app = None # Global variable to store the Qt Application

### function to remove the TMS pulse artifact
def tms_pulse_removal_init(raw,sfreq,
                           events_sample,
                           window=(-0.002, 0.010), #(-0.002, 0.005),
                           smooth_window=(-0.002, 0.002),
                           span=2):
    
    window = np.array([w * sfreq for w in window]) # translate window in samples

    window_len = int(window[1] - window[0]) # length of window in samples


    smooth_window = np.array([int(sw*sfreq) for sw in smooth_window]) # translate smooth_window in samples
 
    
    # Defining the function to be applied
    def tms_pulse_removal(y):
    

        for onset in events_sample:
            cut0 = int(onset+window[0])
            cut1 = int(onset+window[1])

            # Substitute data with the reverse of previous data (to remove artifact)
            y[cut0:cut1] = y[cut0-window_len:cut1-window_len][::-1]
            
            # Smooth first "cut"
            y[cut0+smooth_window[0]:cut0+smooth_window[1]] = np.array([np.mean(y[samp-span:samp+span]) for samp in range(cut0+smooth_window[0], cut0+smooth_window[1])])

            # Smooth second "cut"
            y[cut1+smooth_window[0]:cut1+smooth_window[1]] = np.array([np.mean(y[samp-span:samp+span]) for samp in range(cut1+smooth_window[0], cut1+smooth_window[1])])
   
        return y

    raw.apply_function(tms_pulse_removal,picks = 'all',verbose=False)
    
    return raw



# function to plot EEG traces with channel names

def plotly_evoked(evoked, tlims=(-0.3, 0.6)):
    ixs = (tlims[0] < evoked.times) & (evoked.times < tlims[1])
    data = evoked.data[:, ixs] * 1e6
    n_chs, n_times = data.shape
    times = evoked.times[ixs] * 1e3
    
    # Create traces for each channel
    traces = []
    for ch in range(n_chs):
        trace = go.Scatter(
            x=times,
            y=data[ch,:],  # Y-axis (evoked potential data for the channel)
            mode='lines',
            name=evoked.ch_names[ch],
            hovertemplate='Amplitude: %{y:.2f} uV<br>Time: %{x:.2f} ms'
        )
        traces.append(trace)

    # Create layout for the plot
    layout = go.Layout(
        title='',
        xaxis=dict(title='Time (ms)'),
        yaxis=dict(title='Voltage (µV)'),
        hovermode='closest',
        width=1000,  # Set the width in pixels
        height=600
    )

    # Create the figure
    fig = go.Figure(data=traces, layout=layout)

    #if savePath!=False: fig.write_image(savePath)

    
    # Show the interactive plot
    fig.show()
    

# %% Applications Classes
qt_app = None # Global variable to store the Qt Application
def _plot_eeg_butterfly(epochs, ax, interactive):
    """Plot sensor averages in µV, leaving MNE objects in V and ICA sources unscaled."""
    evoked = epochs.average()
    if interactive:
        evoked.plot(axes=ax, show=False, unit=True, time_unit="s",
                    scalings={"eeg": 1e6}, units={"eeg": "µV"})
    else:
        ax.plot(evoked.times, evoked.data.T * 1e6, linewidth=1.5)
        ax.set_xlim(evoked.times[0], evoked.times[-1])
        ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (µV)")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)


class ICAWorkerThread(QThread):
    finished_signal = pyqtSignal(dict)

    def __init__(self, app):
        super().__init__()
        self.app = app

    def run(self):
        # Get Index
        index = self.app.stacked_widget.currentIndex()
        # print(f'Running thread ({index})')

        # Get the current figure and canvas
        fig = self.app.figures[index]

        if index == 0:
            self.plot_overview(fig)
        else:
            self.plot_component(fig, index-1)

        # emit the signal
        data = {
            'done': True
        }

        self.finished_signal.emit(data)

    def _style_scalp(self, ax, index, title, **kwargs):
        """Reflect the live exclusion list, also when a cached map is restored."""
        rejected = index in self.app.ica.exclude
        gray = rejected and self.app.parameters["do_black_white_panel"]
        for image in ax.images:
            image.set_cmap("Greys" if gray else self.app.parameters["cmap"])
            image.set_alpha(0.55 if gray else 1.0)
        ax.set_title(title, color="red" if rejected else self.app.text_color, **kwargs)

    def plot_overview(self, fig):
        if self.app.figure_is_empty[0]:
            components = self.app.ica.get_components()
            bad_channels = self.app.epochs.info['bads']
            ch_names = self.app.epochs.ch_names
            ch_names = [ch for ch in ch_names if ch not in bad_channels]
            new_info = mne.create_info(ch_names, self.app.epochs.info['sfreq'], ch_types='eeg')
            new_info.set_montage(self.app.epochs.get_montage())

            sources = self.app.source_data

            def optimal_subplot_grid(N):
                            # Find the square root of N to start approximating the grid
                            sqrt_N = np.sqrt(N)

                            # If N is a perfect square, use that as the grid dimensions
                            if sqrt_N == int(sqrt_N):
                                return int(sqrt_N), int(sqrt_N)

                            # Get the column count by rounding up the square root
                            cols = np.ceil(sqrt_N)

                            # Compute the required rows given the column count
                            rows = N // cols
                            if N % cols != 0:
                                rows += 1

                            return int(rows), int(cols)
            rows, cols = optimal_subplot_grid(self.app.n_components)
            
            if rows > 5:
                rows = 5
                cols = int(np.ceil(self.app.n_components / rows))

            gs = gridspec.GridSpec(3 * rows, cols, fig)  # 3 rows per component

            for i in range(self.app.n_components):
                row_idx = i // cols
                col_idx = i % cols
                
                # Create the topomap axis using GridSpec
                ax_topo = fig.add_subplot(gs[3*row_idx:3*row_idx+2, col_idx])
                mne.viz.plot_topomap(components[:, i],
                                     new_info,
                                     axes=ax_topo,
                                     cmap=self.app.parameters['cmap'],
                                     show=False)
                
                # Create the time series axis right below the topomap using GridSpec
                ax_time = fig.add_subplot(gs[3*row_idx+2, col_idx])
                
                # Average each component's time course across epochs.
                component_epochs = sources[:, i, :]
                mean_activity = np.mean(component_epochs, axis=0)
                ax_time.axvline(0, color='k', linestyle='--', alpha=0.5)  # Add a vertical line at time 0
                ax_time.plot(self.app.epochs.times, mean_activity)
                t0, t1 = self.app.parameters['overview_avg_xlim'][0], self.app.parameters['overview_avg_xlim'][1]
                t0 = [self.app.epochs.times[0] if t0 is None else self.app.epochs.times[self.app.epochs.time_as_index(t0)]][0]
                t1 = [self.app.epochs.times[-1] if t1 is None else self.app.epochs.times[self.app.epochs.time_as_index(t1)]][0]
                ax_time.set_xlim([t0, t1])  # Set your x-limits
                ax_time.set_xticks([],[])
                ax_time.set_yticks([],[])
                ax_time.set_facecolor((1,1,1,self.app.parameters['bg_alpha']))  # Set the background color to white

            self.app.figure_is_empty[0] = False

        for i in range(self.app.n_components):
            self._style_scalp(fig.axes[i*2], i, self.app.ica_labels[i], fontsize=9, pad=2)
        return

    def plot_component(self, fig, comp):
        if self.app.figure_is_empty[comp+1]:
            # Clear Current Figure
            fig.clf()

            # Get data
            epochs = self.app.epochs.copy()
            ica = self.app.ica.copy()
            sources = self.app.source_data

            # Get the component epochs
            component_epochs = sources[:, comp, :]

            # Initializing Figure
            gs = fig.add_gridspec(6, 2)
            axs = [
                fig.add_subplot(gs[0:2, 0]), # Evoked
                fig.add_subplot(gs[0:2, 1]), # Evoked - Component
                fig.add_subplot(gs[2:5, 0]), # Trials
                fig.add_subplot(gs[2:4, 1]), # PSD
                fig.add_subplot(gs[5:6, 0]), # Average
                fig.add_subplot(gs[4:6, 1]), # Topo
            ]

            # Trials/Epochs
            im = axs[2].imshow(component_epochs,
                               aspect='auto',
                               cmap=self.app.parameters['cmap'])
            axs[2].set_title('Component Activity')
            axs[2].set_xticks([epochs.time_as_index(0)[0]], [''])
            axs[2].set_ylabel('Trial')

            # PSD
            f1, f2 = self.app.parameters['psd_xlim']
            if f1 is None:
                f1 = 1
            if f2 is None:
                f2 = 50
            spec, freqs = mne.time_frequency.psd_array_multitaper(component_epochs, sfreq=epochs.info['sfreq'], fmin=f1, fmax=f2, verbose=False)
            spec = 10 * np.log10(spec)
            axs[3].plot(freqs, np.mean(spec, axis=0), linewidth=1.5)
            axs[3].set_xlim([f1, f2])
            axs[3].set_title('Power Spectrum')
            axs[3].set_xlabel('Frequency (Hz)')
            axs[3].set_ylabel('Power (dB)')

            # Average
            mean_activity = np.mean(component_epochs, axis=0)
            axs[4].plot(epochs.times, mean_activity, linewidth=1.5)
            axs[4].set_xlim([epochs.times[0], epochs.times[-1]])
            axs[4].set_title('Average Activity')
            axs[4].set_xlabel('Time (s)')
            axs[4].set_ylabel('ICA amplitude (a.u.)')

            # Topo
            ica.plot_components([comp],
                                axes=axs[5],
                                cmap=self.app.parameters['cmap'],
                                title='',
                                # image_interp='nearest',
                                show=False)

            # Noting that the figure is not empty anymore
            self.app.figure_is_empty[comp+1] = False
        
        self._style_scalp(fig.axes[5], comp, "Topography")
        # Show the evoked signal after applying the current component exclusions.
        if self.app.changing_component is not None or not np.any(self.app.dataset_is_updated): # Update Dataset Evoked Signal if Needed 
            self.app.clear_epochs, self.app.clear_var = self.apply_dropping()
            self.app.dataset_is_updated = [False] * (self.app.n_components)
            self.app.component_is_updated = [False] * (self.app.n_components)
            if self.app.changing_component == comp:
                self.app.component_is_updated[comp] = True
        
        if not self.app.dataset_is_updated[comp]:
            ax = fig.axes[0]
            ax.clear()
            # Display Dataset Evoked Signal
            _plot_eeg_butterfly(self.app.clear_epochs, ax, self.app.parameters['interactive_butterfly'])
            ax.set_title(f'Dataset ({self.app.clear_var:.2f}%)')

        # Signal with Current ICA Component Removed
        if not self.app.component_is_updated[comp]:
            new_epochs, new_var = self.apply_dropping(comp)
            ax = fig.axes[1]
            ax.clear()
            _plot_eeg_butterfly(new_epochs, ax, self.app.parameters['interactive_butterfly'])
            ax.set_title(f'Dataset - ICA{str(comp).zfill(3)} ({new_var:.2f}%)')
        
        self.app.changing_component = None
        self.app.dataset_is_updated[comp] = True
        self.app.component_is_updated[comp] = True
        return

    def apply_dropping(self, new_exclude = None):
        # Get data
        epochs = self.app.epochs.copy()
        ica = self.app.ica.copy()

        if new_exclude is not None:
            ica.exclude += [new_exclude]

        # Calculate New Explained Variance
        ica.apply(epochs, verbose=False)
        epochs.apply_baseline(verbose=None) # ICA can introduce DC shifts
        after_removal = np.sum(epochs.get_data(copy=False)**2)

        var = 100 * (after_removal/self.app.original_explained_variance)

        return epochs, var

class ICABlockingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setModal(True)
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Processing... Please wait."))
        self.setLayout(layout)

class ICA_Application(QWidget):
    def __init__(self, ica, epochs,
                 cmap='jet',
                 apply_baseline = False, #True
                 psd_xlim = [None, None],
                 interactive_butterfly = True,
                 overview_avg_xlim = [None, None],
                 bg_alpha=1,
                 do_black_white_panel=True, iclabel_tags=None):
        super().__init__()
        self.setWindowTitle('ICApp')

        # Main Inputs:
        self.ica = ica.copy()
        self.epochs = epochs
        self.epochs.pick('eeg')
        if apply_baseline:
            self.epochs.apply_baseline(verbose=None)

        # Get Main Parameters:
        self.exclude = np.sort(self.ica.exclude).tolist()
        self.n_components = self.ica.n_components_
        self.ica_labels = [f'ICA{i:03d}' for i in range(self.n_components)]
        # Tags follow the original MNE component order, even after sorting or restoring.
        if iclabel_tags is not None:
            if len(iclabel_tags) != self.n_components:
                raise ValueError("Expected one ICLabel tag per ICA component.")
            self.ica_labels = [
                f"{name} - {tag.capitalize()}" if tag else name
                for name, tag in zip(self.ica_labels, iclabel_tags)
            ]
        self.original_explained_variance = np.sum(epochs.get_data(copy=False)**2)

        # Return value
        self.returnValue = None

        # User Parameters
        self.parameters = {
            'cmap': cmap,
            'psd_xlim': psd_xlim,
            'interactive_butterfly': interactive_butterfly,
            'bg_alpha': bg_alpha,
            'do_black_white_panel': do_black_white_panel,
            'overview_avg_xlim': overview_avg_xlim,
        }

        # Get the source signals for all components
        source_epochs = self.ica.get_sources(epochs)
        self.source_data = source_epochs.get_data(copy=False)

        # Plot Control
        self.dataset_is_updated = [False] * (self.n_components)
        self.component_is_updated = [False] * (self.n_components)
        self.changing_component = None

        # Setting Parameters to Plot Styles and Colors
        self.plot_style_and_colors()

        # Initializing UI
        self.initUI()
        self.figure_is_empty = [True] * (self.n_components + 1)

        # Move existing components to the bad list
        self.exclude_items()

        # Blocking Dialog
        self.dialog = ICABlockingDialog(self)

        # Worker Thread
        self.thread = ICAWorkerThread(self)
        self.thread.finished_signal.connect(self.update_plot)
        self.thread.finished_signal.connect(self.dialog.close)

        # Make UI Pop UP
        self.show()
        self.activateWindow()
        self.raise_()
        self.setWindowState(Qt.WindowActive)
        self.showMaximized()
        
        # Request Update
        self.request_update()
        
    def initUI(self):
        # Setting up layouts
        main_layout = QHBoxLayout()
        left_layout = self.setup_left_layout()
        right_layout = self.setup_right_layout()

        # Adding layouts to main layout
        main_layout.addLayout(left_layout)
        main_layout.addLayout(right_layout)

        # Set the layout
        self.setLayout(main_layout)

        # Set buttons starting state
        self.button_left.setEnabled(False)
        self.button_left.setText('Overview')
        self.button_right.setText('Single Component View')
        self.button_right.setToolTip('Inspect an individual ICA component')

    def setup_left_layout(self):
        left_layout = QVBoxLayout()

        # Labels
        self.good_label = self.create_centered_label('Kept Components')
        self.bad_label = self.create_centered_label('Removed Components')

        # List widgets
        self.list1 = self.create_list_widget(self.move_item_to_list2)
        self.list2 = self.create_list_widget(self.move_item_to_list1)
        for index, label in enumerate(self.ica_labels):
            item = QListWidgetItem(label)
            # Keep the MNE index independent of the label and the sorted row.
            item.setData(Qt.UserRole, index)
            item.setTextAlignment(Qt.AlignCenter)
            self.list1.addItem(item)

        # Buttons
        self.change_component_button = self.create_button('Remove/Restore [R]', self.change_item, 'R', 'Drop/Restore the selected component\n(Shortcut: R)')
        self.home_button = self.create_button('Home [H]', self.go_home, 'H', 'Go to the overview page\n(Shortcut: H)')
        self.show_button = self.create_button('Show [S]', self.show_item, 'S', 'Show the selected component\n(Shortcut: S)')
        self.save_ica_button = self.create_button('Save ICA', self.save_ica, 'Ctrl+S', 'Save the ICA object\n(Shortcut: Ctrl+S)')
        self.save_figure_button = self.create_button('Save Figure', self.save_figure, 'Ctrl+Shift+S', 'Save the current figure\n(Shortcut: Ctrl+Shift+S)')

        # Keep the selected list focused when clicking Show or Remove/Restore.
        self.show_button.setFocusPolicy(Qt.NoFocus)
        self.change_component_button.setFocusPolicy(Qt.NoFocus)

        # Watermark
        watermark = QLabel("Couto, B.A.N. ICApp (2023).", self)
        watermark.setStyleSheet("color: rgba(200, 200, 200, 128); font-size: 8px;")
        watermark.setAlignment(Qt.AlignCenter | Qt.AlignBottom)

        # Add widgets to left layout
        widgets = [
            self.good_label,
            self.list1,
            self.bad_label,
            self.list2,
            self.change_component_button,
            self.home_button,
            self.show_button,
            self.save_ica_button,
            self.save_figure_button,
            watermark]
        
        metrics = self.list1.fontMetrics()
        text_width = max(metrics.horizontalAdvance(name) for name in self.ica_labels)
        panel_width = max(150, text_width + self.list1.verticalScrollBar().sizeHint().width() + 16)
        for w in widgets:
            if isinstance(w, QWidget):
                w.setMaximumWidth(panel_width)
                left_layout.addWidget(w)
            else:
                left_layout.addLayout(w)

        return left_layout

    def setup_right_layout(self):
        right_layout = QVBoxLayout()

        # Navigation buttons
        self.button_left = self.create_button('<', self.go_left, QtGui.QKeySequence(Qt.CTRL + Qt.Key_Left), 'Go to the previous page\n(Shortcut: Ctrl+Left)')
        self.button_right = self.create_button('>', self.go_right, QtGui.QKeySequence(Qt.CTRL + Qt.Key_Right), 'Go to the next page\n(Shortcut: Ctrl+Right)')

        # Number input
        self.page_number_input = QLineEdit(self)
        self.page_number_input.setFixedWidth(60)
        self.page_number_input.setPlaceholderText('Home')
        self.page_number_input.setToolTip(f'ICA index (0–{self.n_components - 1})')
        self.page_number_input.setAlignment(Qt.AlignCenter)
        self.page_number_input.returnPressed.connect(self.go_to_page)

        # Add navigation widgets to layout
        nav_button_layout = QHBoxLayout()
        for widget in [self.button_left, self.page_number_input, self.button_right]:
            nav_button_layout.addWidget(widget)
        right_layout.addLayout(nav_button_layout)

        # Pages
        self.setup_pages()

        # Add stacked widget to layout
        right_layout.addWidget(self.stacked_widget)

        return right_layout

    def setup_pages(self):
        self.stacked_widget = QStackedWidget()
        self.labels = []
        self.figures = []
        self.canvases = []

        # Overview page
        page, label, fig, canvas = self.create_page('Overview')
        self.labels.append(label)
        self.figures.append(fig)
        self.canvases.append(canvas)
        self.stacked_widget.addWidget(page)

        # Component pages
        for item in self.ica_labels:
            page, label, fig, canvas = self.create_page(item)
            self.labels.append(label)
            self.figures.append(fig)
            self.canvases.append(canvas)
            self.stacked_widget.addWidget(page)

    def create_page(self, title):
        page = QWidget()
        page_layout = QVBoxLayout()
        label = self.create_centered_label(title)
        fig = Figure(figsize=(10, 10), layout='constrained')
        canvas = FigureCanvas(fig)
        page_layout.addWidget(label)
        page_layout.addWidget(canvas)
        page.setLayout(page_layout)
        return page, label, fig, canvas

    def create_button(self, text, slot, shortcut=None, tooltip=None):
        btn = QPushButton(text, self)
        btn.clicked.connect(slot)
        if shortcut is not None:
            QShortcut(QtGui.QKeySequence(shortcut), self).activated.connect(slot)
        if tooltip is not None:
            btn.setToolTip(tooltip)
        return btn

    def create_centered_label(self, text):
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        return label

    def create_list_widget(self, double_click_slot):
        list_widget = QListWidget()
        list_widget.setSortingEnabled(True)
        list_widget.itemDoubleClicked.connect(double_click_slot)
        return list_widget

    def go_home(self):
        self.switch_to_page(0)

    def show_item(self):
        current_widget = QApplication.focusWidget()
        current_item = None

        if current_widget in [self.list1, self.list2] and current_widget.selectedItems():
            current_item = current_widget.selectedItems()[0]

        if current_item is not None:
            self.show_component(current_item.data(Qt.UserRole))

    def change_item(self):
        current_widget = QApplication.focusWidget()
        current_item = None

        if current_widget in [self.list1, self.list2] and current_widget.selectedItems():
            current_item = current_widget.selectedItems()[0]

        if current_item is not None:
            if current_widget == self.list1:
                self.move_item_to_list2()
            else:
                self.move_item_to_list1()

    def move_item_to_list2(self):
        current_item = self.list1.currentItem()
        if current_item is not None:
            self.list1.takeItem(self.list1.row(current_item))
            self.list2.addItem(current_item)
            self.ica.exclude = self.get_bads()
            self.changing_component = current_item.data(Qt.UserRole)
            self.request_update()

    def move_item_to_list1(self):
        current_item = self.list2.currentItem()
        if current_item is not None:
            self.list2.takeItem(self.list2.row(current_item))
            self.list1.addItem(current_item)
            self.ica.exclude = self.get_bads()
            self.changing_component = current_item.data(Qt.UserRole)
            self.request_update()

    def go_left(self):
        current_index = self.stacked_widget.currentIndex()
        if current_index > 0:
            self.switch_to_page(current_index - 1)

    def go_right(self):
        current_index = self.stacked_widget.currentIndex()
        if current_index < self.stacked_widget.count() - 1:
            self.switch_to_page(current_index + 1)

    def go_to_page(self):
        value = self.page_number_input.text().strip()
        if value.isdecimal() and 0 <= int(value) < self.n_components:
            self.show_component(int(value))
        else:
            self.display_component_index(self.stacked_widget.currentIndex())

    def show_component(self, component):
        # The overview occupies stack slot 0. Only Qt pages have this offset.
        self.switch_to_page(component + 1)

    def display_component_index(self, page):
        self.page_number_input.setText(str(page - 1) if page else '')

    def switch_to_page(self, i):
        self.stacked_widget.setCurrentIndex(i)
        self.display_component_index(i)
        self.current_page = i
        if i == 0:
            self.button_right.setEnabled(True)
            self.button_left.setEnabled(False)
            self.button_left.setText('Overview')
            self.button_right.setText('Single Component View')
            self.button_right.setToolTip('Inspect an individual ICA component')
        elif i==1:
            self.button_left.setEnabled(True)
            self.button_left.setText('Overview')
            self.button_left.setToolTip('Go to the overview')
            self.button_right.setEnabled(True)
            self.button_right.setText('Next >')
            self.button_right.setToolTip('Go to the next component')
        elif i==self.n_components:
            self.button_left.setEnabled(True)
            self.button_left.setText('< Previous')
            self.button_left.setToolTip('Go to the previous component')
            self.button_right.setEnabled(False)
            self.button_right.setText('Last Component')
        else:
            self.button_left.setEnabled(True)
            self.button_left.setText('< Previous')
            self.button_left.setToolTip('Go to the previous component')
            self.button_right.setEnabled(True)
            self.button_right.setText('Next >')
            self.button_right.setToolTip('Go to the next component')
        self.request_update()

    def request_update(self):
        # Get Index
        # index = self.stacked_widget.currentIndex()
        # print(f'Requesting update ({index})')

        self.thread.start()
        self.dialog.exec_()

    def update_plot(self):
        # Get Index
        index = self.stacked_widget.currentIndex()
        # print(f'Updating plot ({index})')
        canvas = self.canvases[index]
        canvas.draw()

    def get_bads(self):
        return sorted(self.list2.item(row).data(Qt.UserRole)
                      for row in range(self.list2.count()))

    def exclude_items(self):
        excluded = set(self.exclude)
        for row in range(self.list1.count() - 1, -1, -1):
            if self.list1.item(row).data(Qt.UserRole) in excluded:
                self.list2.addItem(self.list1.takeItem(row))

    def plot_style_and_colors(self):
        palette = QApplication.palette()
        bg_color = palette.color(QtGui.QPalette.Background)
        self.bg_color = bg_color.name()
        text_color = palette.color(QtGui.QPalette.WindowText)
        self.text_color = text_color.name()

        # Plot Visual Parameters
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': 'Arial',
            'font.size': 8,
            'axes.titlesize': 10,
            'axes.labelsize': 8,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'text.color': self.text_color,
            'axes.labelcolor': self.text_color,
            'axes.edgecolor': self.text_color,
            'xtick.color': self.text_color,
            'ytick.color': self.text_color,
            'figure.facecolor': self.bg_color,
            'axes.facecolor': (1,1,1,self.parameters['bg_alpha'])})

    def save_figure(self):
        # Get Index
        index = self.stacked_widget.currentIndex()
        # print(f'Saving figure ({index})')

        # Get the current figure and canvas
        fig = self.figures[index]

        # Save the figure
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getSaveFileName(self, "Save Figure", "", "PNG Files (*.png);;JPEG Files (*.jpg);; SVG Files (*.svg);;All Files (*)", options=options)
        if fileName:
            fig.savefig(fileName)

    def save_ica(self):
        # Save the figure
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getSaveFileName(self, "Save ICA", "", "ICA Files (*-ica.fif);;;;All Files (*)", options=options)
        if fileName:
            if not fileName.endswith('-ica.fif'):
                fileName += '-ica.fif'
            self.ica.save(fileName, overwrite=True)

    def closeEvent(self, event):
        plt.close('all')
        self.ica.exclude = self.get_bads()
        self.returnValue = self.ica
        event.accept()

# %% Application Calls:
def ICApp(ica, epochs,
          cmap='turbo',
          apply_baseline = True,
          psd_xlim = [None, None],
          interactive_butterfly = True,
          overview_avg_xlim = [None, None],
          do_black_white_panel=True, iclabel_tags=None):
    global qt_app

    if qt_app is None:
        qt_app = QApplication(sys.argv)

    print('Running ICApp...')
    ex = ICA_Application(ica, epochs,
                         cmap=cmap,
                         apply_baseline=apply_baseline,
                         psd_xlim=psd_xlim,
                         interactive_butterfly=interactive_butterfly,
                         overview_avg_xlim=overview_avg_xlim,
                         do_black_white_panel=do_black_white_panel,
                         iclabel_tags=iclabel_tags)
    ex.show()

    try:
        qt_app.exec_()
    except SystemExit:
        pass
    return ex.returnValue




# GMFP
def get_gmfp(epoch, channels='all'):
    if channels == 'all':
        channels = epoch.ch_names
    epochs = epoch.copy().pick(channels)
    data = epochs.average().get_data()
    gmfp = np.sqrt(np.mean(data**2, axis=0))
    return gmfp

def plot_gmfp(epochs,channels='all',  ax=None, show=True):
    if ax is None:
        fig, ax = plt.subplots(1, 1)
    gmfp = get_gmfp(epochs, channels=channels)
    ax.plot(epochs.times, gmfp * 1e6)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('GMFP (µV)')
    ax.set_xlim(epochs.times[0], epochs.times[-1])
    nchs = len(epochs.ch_names)
    if channels != 'all':
        nchs = len(channels)
    ax.set_title(f'Global Mean Field Power ({nchs} channels)')
    if show:
        plt.show()
    else:
        plt.close()
        
    return gmfp
    
# ERSP
def get_ersp(epochs, channel, freqs=(8, 50), n_cycles=3.5):
    sfreq = epochs.info['sfreq']
    times = epochs.times
    freqs = np.arange(freqs[0], freqs[1], 1)
    t0 = np.argmin(np.abs(times))

    # Get Channel Data
    data = epochs.get_data()[:,epochs.ch_names.index(channel), :] # (Trials, Channel, Times)
    data = data[:, np.newaxis, :]

    ersp = mne.time_frequency.tfr_array_morlet(
        data,
        sfreq=sfreq,
        freqs=freqs,
        n_cycles=n_cycles,
        output='power'
    )

    ersp = ersp[:,0,:,:] # (Trial, 1, Freq, Time)
    ersp = np.mean(ersp, axis=0) # (Freq, Time)

    # Get Baseline
    baseline = ersp[:, :t0]
    baseline = np.mean(baseline, axis=1)

    # Apply Baseline
    ersp = ersp / baseline[:, np.newaxis]

    return ersp, freqs

def plot_ersp(epochs, channel,
              crop_edges=.1,
              freqs=(8, 50),
              n_cycle=3.5,
              show=False,
              ax=None):
    
    ersp, freqs = get_ersp(epochs,
                            channel,
                            freqs=freqs,
                            n_cycles=n_cycle)
    
    times = epochs.times

    # Crop Edges
    if crop_edges:
        edges_samples = int(crop_edges * epochs.info['sfreq'])
        ersp = ersp[:, edges_samples:-edges_samples]
        times = times[edges_samples:-edges_samples]
    # Plot
    if ax is None:
        fig, ax = plt.subplots(1, 1)
    
    ax.imshow(10*np.log10(ersp),
                aspect='auto',
                origin='lower',
                cmap='jet',
                extent=[times[0], times[-1], freqs[0], freqs[-1]])
    ax.set_title('ERSP for Channel ' + channel)
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (ms)')

    average_over_times = 10*np.log10(ersp.mean(axis=1))
    divider = make_axes_locatable(ax)
    small_ax = divider.append_axes("right", size="20%", pad=0.05)
    small_ax.plot(average_over_times, freqs, color='k')
    peak_freq = freqs[np.argmax(average_over_times)]
    small_ax.plot(average_over_times.max(), peak_freq, 'r*')
    small_ax.set_ylim(freqs[0], freqs[-1])
    small_ax.set_yticklabels([])  # Hide y ticks since they're redundant in this context
    small_ax.axis('off')
    small_ax.text(average_over_times.max(), peak_freq, f'{peak_freq:.2f} Hz')
    if show: plt.show()
    else: plt.close()
    return ersp, freqs



