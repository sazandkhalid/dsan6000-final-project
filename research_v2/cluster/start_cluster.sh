#!/bin/bash
# Run ON the main EC2 instance: starts the Spark master and launches WORKERS (default 3) workers.
set -e
export AWS_DEFAULT_REGION=us-east-1
cd "$(dirname "$0")"
MASTER_IP=$(hostname -I | awk '{print $1}')
~/spark-4.3.0-bin-hadoop3/sbin/start-master.sh --host "$MASTER_IP"
sed "s/__MASTER_IP__/$MASTER_IP/" worker-userdata.sh > /tmp/userdata.sh

TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
MY_ID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
q() { aws ec2 describe-instances --instance-ids "$MY_ID" --query "Reservations[0].Instances[0].$1" --output text; }

aws ec2 run-instances --count "${WORKERS:-3}" --instance-type "${WORKER_TYPE:-m5.large}" \
  --image-id "$(q ImageId)" --subnet-id "$(q SubnetId)" \
  --security-group-ids "$(q 'SecurityGroups[0].GroupId')" --key-name "$(q KeyName)" \
  --iam-instance-profile Name=LabInstanceProfile \
  --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,DeleteOnTermination=true}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=acled-spark-worker}]' \
  --user-data file:///tmp/userdata.sh \
  --query "Instances[].InstanceId" --output text | tee worker_ids.txt
