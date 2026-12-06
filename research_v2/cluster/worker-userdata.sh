#!/bin/bash
# Boot script for an ephemeral Spark worker (EC2 user-data).
# Safety net: the instance terminates itself after 5 hours.
shutdown -h +300
exec > /var/log/spark-worker-setup.log 2>&1
set -ex
apt-get update -y
apt-get install -y openjdk-21-jre-headless
cd /home/ubuntu
wget -q https://archive.apache.org/dist/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz \
  || wget -q https://dlcdn.apache.org/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz
tar -xzf spark-4.3.0-bin-hadoop3.tgz
chown -R ubuntu:ubuntu spark-4.3.0-bin-hadoop3
sudo -u ubuntu /home/ubuntu/spark-4.3.0-bin-hadoop3/sbin/start-worker.sh spark://__MASTER_IP__:7077
