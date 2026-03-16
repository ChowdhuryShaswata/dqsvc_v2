# MSRG Cloud

From the home page: [https://wiki.msrg.utoronto.ca/home](https://wiki.msrg.utoronto.ca/home)

> ## Access requirements
>
> 1. **Ask Yuqiu to create a user account** for you in the MSRG internal
>    authentication system.
> 
> 2. Make sure you are connected to the **MSRG internal network**, either by:
> 
>    * Being physically in the lab and connecting to **MSRGWifi**, or
>    * Connecting remotely through **MSRGVPN**
> 
> 3. Ask Yuqiu to also **create VPN credentials** for you
>    (this is separate from the internal authentication system).
>    Carefully follow the VPN setup instructions that will be sent to you.
> 
> 4. Once ready, go to:
> 
> ```
> https://cloud.msrg.utoronto.ca/
> ```
> 
> Log in with your credentials and start using the cloud
> (**OpenNebula private cloud**).

---

## In practice (VPN setup notes)

* Ask **Yuqiu or Michalis** for VPN access.
  They will provide:

  * login
  * password
  * VPN certificate
  * QR code for the authenticator app (for OTP)

* On **Windows**, OpenVPN works well (not sure about macOS).

* Import the VPN certificate into OpenVPN.

* When connecting, use:

```
password = OTP + account_password
```

Where:

* `OTP` is the current code from your authenticator app
* `account_password` is the password sent by Yuqiu
  (this can be changed later from the MSRG internal websites, but not sure where, leave it as is to avoid problems for now)

## Internal services accessible after VPN connection

Once connected to the VPN, you can access the following services from any network:

* [https://wiki.msrg.utoronto.ca/](https://wiki.msrg.utoronto.ca/)
* [https://ldap2.msrg.utoronto.ca:5001/](https://ldap2.msrg.utoronto.ca:5001/)
* [https://firewall.msrg.utoronto.ca/](https://firewall.msrg.utoronto.ca/)
* [https://cloud.msrg.utoronto.ca](https://cloud.msrg.utoronto.ca/#templates-tab)

---

## Setup SSH key

Go to the **Settings** tab on
[https://cloud.msrg.utoronto.ca/#settings-tab](https://cloud.msrg.utoronto.ca/#settings-tab)

Click **“Update SSH key”** and paste your **public SSH key** there.

If you do not already have an SSH key, look up how to generate one for your
platform (Windows / macOS / Linux) and then copy the contents of your
public key file (typically `~/.ssh/id_rsa.pub` or `~/.ssh/id_ed25519.pub`).


## Create a new VM instance

On [https://cloud.msrg.utoronto.ca/#provision-tab](https://cloud.msrg.utoronto.ca/#provision-tab) or [https://cloud.msrg.utoronto.ca/#vms-tab](https://cloud.msrg.utoronto.ca/#vms-tab), create a VM, use `Main Ubuntu 24.04` template and select an amount of **Physical CPU = Virtual CPU**
to reduce virtualization overhead. Also select a sufficiently large disk size and memory (RAM) according to your workload.

---

## Connect to the VM

After the VM is created, find its **private IP address** (typically
starting with `10.0.1.X`) and connect using:

```bash
ssh ubuntu@10.0.1.X
```

Once you confirm the connection works, disconnect:

```bash
exit
```

---

## Send project files to the VM

From your local machine:

```bash
cd ..
zip -r dqsvc_v2.zip dqsvc_v2
scp dqsvc_v2.zip ubuntu@10.0.1.X:~
```

Reconnect and extract:

```bash
ssh ubuntu@10.0.1.X
unzip dqsvc_v2.zip
```

---

## Install Miniconda

```bash
# Run the script that install miniconda + setup the environment
cd dqsvc_v2
bash conda_setup.sh
source ~/.bashrc
```

---

## Run experiments

```bash
conda activate dqsvc_v2
python main.py --save-plot results/smoke-kernel.png
```

## Monitor progress and CPU usage (multithreading)

While your experiments are running, you can monitor CPU usage and check
whether your script is effectively using multiple cores.

Open a new terminal and connect to the server again and run:

```bash
htop
```

Useful tips inside `htop`:

* Press **`H`** to show/hide user threads
* Press **`1`** to display **per-core CPU usage**
* Press **`F6`** to sort by CPU usage
* Press **`F5`** for tree view (useful to see spawned workers / subprocesses)

If your script uses multithreading or multiprocessing, you should see:

* Multiple CPU cores being used
* Several Python processes or threads consuming CPU

Other useful commands:

```bash
# Show CPU usage per core (simple view)
mpstat -P ALL 1

# Show running python processes
ps aux | grep python

# Watch memory usage
watch -n 1 free -h
```

---

## Gather results back to your local machine

Once the experiments are finished, you can copy the generated results back
to your local computer using `scp`.

From your **local machine**:

```bash
scp -r ubuntu@10.0.1.X:~/dqsvc_v2/results ./results_vm
```

This will download the entire `results` directory into a local folder
called `results_vm`.

You can also copy a single file:

```bash
scp ubuntu@10.0.1.X:~/dqsvc_v2/results/smoke-kernel.png .
```

If you have many files or large outputs, it can be useful to compress them first on the VM:

```bash
ssh ubuntu@10.0.1.X
cd dqsvc_v2
tar -czf results.tar.gz results
exit
```

Then download:

```bash
scp ubuntu@10.0.1.X:~/dqsvc_v2/results.tar.gz .
```

Perfect 👍 — here is a **clean integrated section** you can append at the end of your document.
I kept your **practical tone**, corrected some technical inaccuracies, simplified steps, and made it more robust for future users.

---

## Keep experiments running after disconnecting (background jobs)

From: https://wiki.msrg.utoronto.ca/computing-guides/keep-experiments-alive

If you launch long experiments over SSH, they will normally stop when you close
your terminal. To avoid this, you can run them in the background and detach them
from your shell.

### Run experiment in background

From the VM:

```bash
conda activate dqsvc_v2
python main.py --save-plot results/smoke-kernel.png >> job_output.txt 2>&1 &
```

Explanation:

* `>> job_output.txt` → append logs to a file
* `2>&1` → redirect errors to the same file
* `&` → run the process in the background

---

### Check that the job is running

```bash
jobs -l
```

You should see something like:

```
[1]  12345 Running python main.py ...
```

Where:

* `1` → job ID
* `12345` → process PID

---

### Detach the job from the shell

```bash
disown %1
```

(or)

```bash
disown 12345
```

After this step, the experiment will **continue running even if you disconnect
from SSH**. Check that it's not appearing in `jobs -l` anymore.

You can safely exit:

```bash
exit
```

---

### Verify that the experiment is still running

Reconnect later and check:

```bash
htop
```

or

```bash
ps aux | grep python
```

You should still see your experiment consuming CPU.