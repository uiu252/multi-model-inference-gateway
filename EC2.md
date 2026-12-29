# Deploy on one EC2 T4

## 1. Launch the instance

In the EC2 console, choose an On-Demand `g4dn.xlarge` with the x86_64
**Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)**. This AMI
includes the NVIDIA driver. Use an EBS root volume with 80 GiB as a starting
size for Docker images and downloaded model weights. Select an SSH key pair
and allow inbound SSH on port 22 from your current public IP. Leave the API
and dashboard ports closed to inbound traffic.

Check the Region's **Running On-Demand G and VT instances** quota if the
launch is blocked. One g4dn.xlarge requires four available vCPUs under that
quota. [AWS AMI release notes](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-ami-gpubaseoss-ul2204-2026-10-05.html) · [EC2 On-Demand quotas](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-on-demand-instances.html)

## 2. Verify the GPU and Docker

Connect from PowerShell using the instance's public DNS name. Replace the
key path and host in the examples.

```powershell
ssh -i "C:\path\to\key.pem" ubuntu@EC2_HOST
```

On EC2, confirm the instance can see the T4 and Docker has the Compose
plugin. If Docker or Compose is missing, follow Docker's Ubuntu installation
steps. If `nvidia-ctk` is missing, install NVIDIA Container Toolkit using
NVIDIA's Apt instructions. If `nvidia-smi` fails on the host, verify that
the selected AMI includes the GPU driver before continuing. [Docker installation](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

```bash
nvidia-smi
sudo docker compose version
nvidia-ctk --version
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker run --rm --gpus all ubuntu nvidia-smi
```

The last command should also list the T4. It tests that Docker can pass
the GPU through to containers. [NVIDIA sample workload](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

## 3. Copy the project and start the services

From the project directory on Windows, bundle the deployment files and
copy them to EC2. The archive uses the template settings and excludes your
local `.env`.

```powershell
$archive = Join-Path $env:TEMP inference-project.tar.gz
tar -czf $archive Dockerfile .dockerignore .env.example requirements.txt docker-compose.yml docker-compose.monitoring.yml src monitoring scripts
scp -i "C:\path\to\key.pem" $archive ubuntu@EC2_HOST:~/
```

On EC2:

```bash
mkdir -p ~/inference
tar -xzf ~/inference-project.tar.gz -C ~/inference
cd ~/inference
umask 077
cp -n .env.example .env
nano .env
```

Set `GRAFANA_ADMIN_PASSWORD` to a password you choose, and set
`GPU_HOURLY_COST_USD` to your instance's hourly rate in the chosen Region.
Save the file. Use the following Bash function in the EC2 session so future
commands use the same Compose files and profile.

```bash
stack() {
  sudo docker compose -f docker-compose.yml -f docker-compose.monitoring.yml --profile monitoring "$@"
}
stack config --quiet
stack up --build --wait --wait-timeout 1800
stack ps
```

The first startup pulls the container images and downloads the model
weights. Phi-2 starts before TinyLlama. The gateway waits for both model
servers to report healthy.

## 4. Verify both live models and monitoring

On EC2, check health and send one forced request to each tier.

```bash
curl -fsS http://localhost:8080/health
curl -fsS http://localhost:8080/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"What is 2 + 2?","force_model":"small","max_tokens":16}'
curl -fsS http://localhost:8080/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain continuous batching in one sentence.","force_model":"medium","max_tokens":32}'
```

Expect `mock: false` and both backends healthy. Verify that each response
has the requested `model_used` and generated text. If startup fails, inspect
the logs and GPU memory before adjusting either memory budget.

```bash
stack logs --tail 100 vllm-medium vllm-small router dcgm-exporter
nvidia-smi
```

From a second PowerShell window, open an SSH tunnel. Local ports 13000 and
19090 let you keep the Windows mock stack running on its default ports.

```powershell
ssh -i "C:\path\to\key.pem" -N -L 127.0.0.1:13000:127.0.0.1:3000 -L 127.0.0.1:19090:127.0.0.1:9090 ubuntu@EC2_HOST
```

Open [Grafana](http://localhost:13000/d/inference-monitoring) as `admin`.
In [Prometheus targets](http://localhost:19090/targets), check that the
gateway, both vLLM backends, and DCGM exporter are up. The dashboard
should show device utilization and per-model KV-cache usage. Repeat a prompt
with a long shared beginning to give the prefix cache a chance to register
hits. Watch Grafana during the benchmark to see activity under load.

## 5. Benchmark and save the results

Run from the EC2 project directory. The gateway container already has
Python 3.11 and the benchmark dependencies. Running there keeps the load
generator on the instance and avoids measuring the SSH tunnel.

```bash
stack exec -T router python - --base-url http://127.0.0.1:8080 \
  --output-dir /tmp/t4-benchmark < scripts/benchmark.py
mkdir -p benchmarks/results
stack cp router:/tmp/t4-benchmark/results.json benchmarks/results/results.json
stack cp router:/tmp/t4-benchmark/results.md benchmarks/results/results.md
```

From the Windows project directory, copy back both reports after a
successful live run.

```powershell
scp -i "C:\path\to\key.pem" ubuntu@EC2_HOST:~/inference/benchmarks/results/results.json ubuntu@EC2_HOST:~/inference/benchmarks/results/results.md benchmarks/results/
```

Record the instance type, vLLM tag, GPU memory settings, and hourly rate
with the results so the run is reproducible.

## 6. Stop the instance when finished

After copying the reports, run `stack down` on EC2. Then **stop the
instance in the EC2 console** to end On-Demand instance usage charges.
Docker shutdown alone leaves the instance running. The stopped instance
keeps its EBS volume, which can still incur storage charges. [EC2 instance lifecycle](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html)
